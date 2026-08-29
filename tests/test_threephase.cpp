#include "haql/pinn/threephase.h"
#include "haql/pinn/pinn3p.h"
#include <iostream>
#include <cmath>

using namespace haql;
int failures=0;
void check(bool c, const char* m){ if(!c){ std::cerr<<"FAIL: "<<m<<"\n"; ++failures; } }
void close(double a,double b,double tol,const char* m){ if(std::abs(a-b)>tol){ std::cerr<<"FAIL: "<<m<<" "<<a<<" vs "<<b<<"\n"; ++failures; } }

int main(){
  ThreePhaseRelPerm rp;
  // krw monotonic
  check(rp.krw(0.2)==0.0, "krw at Swc");
  check(rp.krw(0.4) > rp.krw(0.3), "krw monotonic");
  check(rp.krw(0.6) > 0.1, "krw at 0.6");
  // kro decreases with Sw/Sg
  check(rp.kro(0.05,0.2) > rp.kro(0.05,0.4), "kro decreases with Sw");
  check(rp.kro(0.1,0.3) < rp.kro(0.05,0.3), "kro decreases with Sg");

  PVTTable pvt(spe1_pvt_data_3p());
  ThreePhaseReservoir res(pvt, rp, 0.24,215,4800,1000,0.05);
  res.set_injector_water(5000,0.05,0.05);
  res.set_producer_bhp(1000,0.95,0.95);

  // water cut monotonic with Sw
  double wc1=res.water_cut(0.3,0.05,1.0);
  double wc2=res.water_cut(0.5,0.05,1.0);
  check(wc2 > wc1, "water cut monotonic");
  close(wc1, 0.01, 0.05, "wc at Sw0.3 ~1%");
  // at Swc water cut 0
  close(res.water_cut(0.2,0.05,1.0), 0.0, 1e-9, "wc at Swc 0");

  // Buckley-Leverett fw at Sw 0.5 ~0.6
  double fw = res.water_cut(0.5,0.05,1.0);
  check(fw > 0.5 && fw < 0.7, "fw 0.5 around 0.6");

  // PDE residuals finite
  auto nn = [](double x,double y,double t)->std::tuple<double,double,double>{
    (void)x;(void)y;(void)t;
    return {0.9, 0.05, 0.3};
  };
  double ro=res.compute_oil_residual(0.5,0.5,50, nn);
  double rw=res.compute_water_residual(0.5,0.5,50, nn);
  double rg=res.compute_gas_residual(0.5,0.5,50, nn);
  check(std::isfinite(ro), "oil residual finite");
  check(std::isfinite(rw), "water residual finite");
  check(std::isfinite(rg), "gas residual finite");

  // MLP forward
  ThreePhasePINNSolver solver({3,16,16},{16,1},{16,1},{16,1}, res, 0.001);
  auto [p,sg,sw]=solver.predict(0.5,0.5,10);
  check(p>0.2 && p<1.5, "p nd range");
  check(sg>=0 && sg<=0.3, "sg range");
  check(sw>=0.2 && sw<=0.8, "sw range");
  double So=1-sg-sw;
  check(So>=0, "So non-negative");

  // capillary
  {
    CapillaryModel cap;
    if (!(cap.pcow(0.25) > cap.pcow(0.5))) { std::cerr<<"FAIL: pcow decreasing\n"; ++failures; }
    if (!(cap.pcgo(0.05) < cap.pcgo(0.2))) { std::cerr<<"FAIL: pcgo increasing\n"; ++failures; }
    if (!(cap.pcow(0.3) > 0 && cap.pcow(0.3) < 20)) { std::cerr<<"FAIL: pcow range\n"; ++failures; }
    ThreePhaseReservoir res2(pvt, rp, 0.24,215,4800,1000,0.05);
    CapillaryModel c; c.Pe_w=5.0; c.lambda_w=1.5;
    res2.set_capillary(c);
    auto nn2 = [](double x,double y,double t)->std::tuple<double,double,double>{ (void)x;(void)y;(void)t; return {0.9, 0.1, 0.35}; };
    double rw2=res2.compute_water_residual(0.5,0.5,10,nn2);
    if (!std::isfinite(rw2)) { std::cerr<<"FAIL: water residual with capillary finite\n"; ++failures; }
  }
  if(failures==0) std::cout<<"All threephase tests passed.\n";
  else std::cerr<<failures<<" failed\n";
  return failures;
}
