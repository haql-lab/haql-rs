#include "haql/haql.h"
#include <iostream>
#include <iomanip>

using namespace haql;

int main(){
  std::cout<<"=== haql Three-Phase (oil-water-gas) Waterflood Demo ===\n";
  PVTTable pvt(spe1_pvt_data_3p());
  ThreePhaseRelPerm relperm = spe1_relperm_3p();
  ThreePhaseReservoir res(pvt, relperm, 0.24, 215, 4800, 1000, 0.05);
  res.set_injector_water(5000, 0.05, 0.05); // 5000 STB/d water
  res.set_producer_bhp(1000, 0.95, 0.95);

  std::cout<<std::fixed<<std::setprecision(2);
  std::cout<<"Water relperm krw(0.3)="<<relperm.krw(0.3)<<" krw(0.5)="<<relperm.krw(0.5)<<" kro(0.1,0.3)="<<relperm.kro(0.1,0.3)<<"\n";

  // Analytical water cut at producer for different Sw
  for(double Sw : {0.2, 0.3, 0.4, 0.5, 0.6}){
    double wc = res.water_cut(Sw, 0.05, 0.8);
    std::cout<<"Sw="<<Sw<<" -> water cut="<<wc*100<<"%\n";
  }

  // PINN three-phase with water cut
  ThreePhasePINNSolver solver({3,64,64,64}, {64,64,1}, {64,64,1}, {64,64,1}, res, 0.001);
  solver.set_t_max(100);
  std::cout<<"\nTraining 5 epochs (demo)...\n";
  solver.train(200, 50, 50, 5, 1.0,1.0,1.0,1.0,1.0,1.0,1.0, 1);

  // Predict at producer over time
  std::cout<<"\nWater cut evolution @ producer:\n";
  std::cout<<"  t(days)   p(psi)   Sg     Sw     wc%\n";
  for(double t : {0.0, 10.0, 50.0, 100.0}){
    auto [p,sg,sw]=solver.predict(0.95,0.95,t);
    double wc = res.water_cut(sw,sg,p);
    std::cout<<std::setw(7)<<t<<" "<<std::setw(8)<<p*4800<<" "<<std::setw(6)<<sg<<" "<<std::setw(6)<<sw<<" "<<std::setw(6)<<wc*100<<"\n";
  }

  // Simple Buckley-Leverett fractional flow check
  std::cout<<"\nFractional flow fw(Sw) (Buckley-Leverett):\n";
  for(double Sw=0.2; Sw<=0.7; Sw+=0.05){
    double fw = relperm.krw(Sw)/(relperm.krw(Sw) + relperm.kro(0.05, Sw)*0.5/0.5); // muw/muo ~1
    // use actual mu ratio via reservoir
    fw = res.water_cut(Sw, 0.05, 1.0);
    std::cout<<"Sw="<<std::setw(4)<<Sw<<" fw="<<fw<<"\n";
  }

  // Well source check
  res.update_well_state(0.8, 0.05, 0.4, 1.0, 0.0, 0.2);
  double qw = res.well_source(0.05,0.05,1);
  double qo = res.well_source(0.95,0.95,0);
  std::cout<<"\nWell source (1/day) water injector: "<<qw<<" oil producer: "<<qo<<"\n";

  std::cout<<"\nP1-6 water phase MVP: oil+water+gas with capillary-free p, Corey kr, water cut & Buckley-Leverett ready.\n";
  return 0;
}
