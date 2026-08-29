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

  // Capillary curves
  CapillaryModel cap = default_capillary();
  cap.Pe_w=3.0; cap.lambda_w=2.0; cap.Pe_g=2.0; cap.lambda_g=2.0;
  ThreePhaseReservoir res_cap(pvt, relperm, 0.24,215,4800,1000,0.05);
  res_cap.set_capillary(cap);
  res_cap.set_injector_water(5000,0.05,0.05);
  res_cap.set_producer_bhp(1000,0.95,0.95);
  std::cout<<"\nCapillary Brooks-Corey (Pe_w=3 psi, lambda=2):\n";
  std::cout<<" Sw   pcow(psi)   pcgo(psi)   pw(psi)@p=4800\n";
  for(double Sw: {0.22,0.3,0.4,0.5,0.6}){
    double Sg=0.05;
    double pcow=cap.pcow(Sw), pcgo=cap.pcgo(Sg);
    double pw=4800 - pcow;
    std::cout<<std::setw(4)<<Sw<<" "<<std::setw(8)<<pcow<<" "<<std::setw(8)<<pcgo<<" "<<std::setw(8)<<pw<<"\n";
  }
  // compare water residual with/without capillary
  auto nn = [](double x,double y,double t)->std::tuple<double,double,double>{ (void)x;(void)y;(void)t; return {0.9,0.1,0.35}; };
  double rw_no = res.compute_water_residual(0.5,0.5,50,nn);
  double rw_cap = res_cap.compute_water_residual(0.5,0.5,50,nn);
  std::cout<<"\nWater residual (1/day) no-cap: "<<rw_no<<" with-cap: "<<rw_cap<<" delta="<<(rw_cap-rw_no)<<"\n";


  // Aquifer demo (Fetkovich)
  ThreePhaseReservoir res_aq(pvt, relperm, 0.24,215,4800,1000,0.05);
  res_aq.set_injector_water(0,0.05,0.05);
  res_aq.set_producer_bhp(1000,0.95,0.95);
  res_aq.set_aquifer(5000, 20.0, 0.5, 0.0, 0.15);
  std::cout<<"\nAquifer Fetkovich (p_aq=5000 psi, J=20 STB/d/psi) at bottom edge y=0:\n";
  for(double y: {0.05, 0.2, 0.5}){
    double p_nd=0.9; // 4320 psi
    double aq = res_aq.aquifer_influx(0.5, y, p_nd);
    std::cout<<" y="<<y<<" aq influx 1/day="<<std::scientific<<std::setprecision(2)<<aq<<std::fixed<<std::setprecision(2)<<" (higher near aquifer)\n";
  }
  // water residual comparison with/without aquifer at near-aquifer point
  auto nn_aq = [](double x,double y,double t)->std::tuple<double,double,double>{ (void)x;(void)y;(void)t; return {0.9,0.1,0.3}; };
  double rw_noaq = res.compute_water_residual(0.5,0.05,50,nn_aq);
  double rw_aq = res_aq.compute_water_residual(0.5,0.05,50,nn_aq);
  std::cout<<std::scientific<<"Water residual at aquifer edge y=0.05 no-aq="<<rw_noaq<<" with-aq="<<rw_aq<<" delta="<<(rw_aq-rw_noaq)<<std::fixed<<" (aquifer adds influx)\n";
  res.update_well_state(0.8, 0.05, 0.4, 1.0, 0.0, 0.2);
  double qw = res.well_source(0.05,0.05,1);
  double qo = res.well_source(0.95,0.95,0);
  std::cout<<"\nWell source (1/day) water injector: "<<qw<<" oil producer: "<<qo<<"\n";

  std::cout<<"\nP1-6 water phase: oil+water+gas with Brooks-Corey capillary, Corey kr, water cut & Buckley-Leverett ready.\n";
  return 0;
}
