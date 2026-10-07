#include "haql/pinn/threephase.h"
#include "haql/core/math.h"
#include <cmath>

namespace haql {

ThreePhaseReservoir::ThreePhaseReservoir(const PVTTable& pvt, const ThreePhaseRelPerm& relperm,
                                         Real phi, Real k, Real p_i, Real dx_block, Real sigma)
  : pvt_(pvt), relperm_(relperm), phi_(phi), k_(k), p_i_(p_i), flux_scale_(BETA_C * k * p_i / (L_ * L_)), sigma_(sigma) {
  auto init = pvt_.evaluate(p_i);
  Bo_ref_ = init.Bo; Bg_ref_ = init.Bg; Rs_ref_ = init.Rs;
  muo_ref_ = init.muo; mug_ref_ = init.mug;
  Bw_ref_ = 1.0; muw_ref_ = 0.5;
  peaceman_.compute(k, h_total_, dx_block);
}
void ThreePhaseReservoir::set_perm_function(std::function<Real(Real,Real)> perm){ perm_func_=std::move(perm); }
Real ThreePhaseReservoir::nd_permeability(Real x, Real y) const { return perm_func_(x,y); }
Real ThreePhaseReservoir::gaussian_factor(Real x, Real y, Real wx, Real wy) const {
  Real r2=(x-wx)*(x-wx)+(y-wy)*(y-wy);
  return math_exp(-r2/(2*sigma_*sigma_))/(2*HAQL_PI_3P*sigma_*sigma_);
}
void ThreePhaseReservoir::set_injector_water(Real rate, Real x, Real y){ injector_={WellControl3P::RATE, rate, 14.7, x, y, 1}; }
void ThreePhaseReservoir::set_injector_gas(Real rate, Real x, Real y){ injector_={WellControl3P::RATE, rate, 14.7, x, y, 2}; }
void ThreePhaseReservoir::set_producer_bhp(Real pwf, Real x, Real y){ producer_={WellControl3P::BHP, 0.0, pwf, x, y, 0}; }
void ThreePhaseReservoir::set_producer_rate(Real rate, Real x, Real y){ producer_={WellControl3P::RATE, rate, 14.7, x, y, 0}; }

Real ThreePhaseReservoir::well_source(Real x, Real y, int phase,
  Real p_prod, Real Sg_prod, Real Sw_prod, Real p_inj, Real Sg_inj, Real Sw_inj) const {
  (void)Sg_inj; (void)Sw_inj;
  Real total=0.0;
  Real invV=inv_volume();
  // producer
  Real So_prod = 1.0 - Sg_prod - Sw_prod;
  if (So_prod < 0) { So_prod = 0; } if (So_prod > 1) { So_prod = 1; }
  // compute per-phase production rate
  if(phase==0){ // oil
    Real q_o_RB=0;
    if(producer_.control==WellControl3P::BHP){
      Real kro=relperm_.kro(Sg_prod, Sw_prod);
      Real muo=pvt_.muo(p_prod*p_i_);
      Real Bo=pvt_.Bo(p_prod*p_i_);
      Real WI=peaceman_.oil_WI(kro,muo,Bo);
      Real dp=(p_prod*p_i_)-producer_.p_wf;
      if(dp>0) q_o_RB=WI*dp*Bo;
    } else {
      q_o_RB=producer_.rate * pvt_.Bo(p_prod*p_i_);
    }
    total += gaussian_factor(x,y,producer_.x,producer_.y)*q_o_RB*invV;
  } else if(phase==1){ // water
    Real q_w_RB=0;
    if(producer_.control==WellControl3P::BHP){
      Real krw=relperm_.krw(Sw_prod);
      Real WI=peaceman_.water_WI(krw, muw_ref_, Bw_ref_);
      Real dp=(p_prod*p_i_)-producer_.p_wf;
      if(dp>0) q_w_RB=WI*dp*Bw_ref_;
    } else {
      // rate controlled producer: assume water cut from krw/(kro+krw)
      Real krw=relperm_.krw(Sw_prod);
      Real kro=relperm_.kro(Sg_prod, Sw_prod);
      Real denom = kro/muo_ref_ + krw/muw_ref_;
      Real fw = (denom>0)? (krw/muw_ref_)/denom : 0;
      q_w_RB=producer_.rate * fw * Bw_ref_;
    }
    total += gaussian_factor(x,y,producer_.x,producer_.y)*q_w_RB*invV;
  } else if(phase==2){ // gas
    if(injector_.rate!=0 && injector_.phase==2){
      Real Bg=pvt_.Bg(p_inj*p_i_);
      Real qgRB=injector_.rate*1000.0*Bg;
      total -= gaussian_factor(x,y,injector_.x,injector_.y)*qgRB*invV;
    }
    // producer gas (free + dissolved)
    Real qg_prod=0;
    if(producer_.control==WellControl3P::BHP){
      Real krg=relperm_.krg(Sg_prod);
      Real kro=relperm_.kro(Sg_prod, Sw_prod);
      Real mug=pvt_.mug(p_prod*p_i_);
      Real muo=pvt_.muo(p_prod*p_i_);
      Real Bg=pvt_.Bg(p_prod*p_i_);
      Real Bo=pvt_.Bo(p_prod*p_i_);
      Real Rs=pvt_.Rs(p_prod*p_i_);
      Real WIg=peaceman_.gas_WI(krg,mug,Bg);
      Real WIo=peaceman_.oil_WI(kro,muo,Bo);
      Real dp=(p_prod*p_i_)-producer_.p_wf;
      if(dp>0) qg_prod = (WIg*Bg + WIo*Rs*Bo/1000.0)*dp; // approx RB
      // convert to RB via Bg
      qg_prod *= 1.0; // already RB
      total += gaussian_factor(x,y,producer_.x,producer_.y)*qg_prod*invV;
    }
  }
  // injector water
  if(phase==1 && injector_.rate!=0 && injector_.phase==1){
    Real qinjRB=injector_.rate * Bw_ref_;
    total -= gaussian_factor(x,y,injector_.x,injector_.y)*qinjRB*invV;
  }
  return total;
}
Real ThreePhaseReservoir::well_source(Real x, Real y, int phase) const {
  return well_source(x,y,phase, well_p_prod_, well_Sg_prod_, well_Sw_prod_, well_p_inj_, well_Sg_inj_, well_Sw_inj_);
}

static Real compute_T(const ThreePhaseReservoir& res, Real x, Real y, Real p_nd, Real Sg, Real Sw, int phase){
  Real k=res.nd_permeability(x,y);
  if(phase==0){ Real kro=res.kro(Sg,Sw); return res.flux_scale()*k*kro/(res.muo(p_nd)*res.Bo(p_nd)); }
  if(phase==1){ Real krw=res.krw(Sw); return res.flux_scale()*k*krw/(res.muw(p_nd)*res.Bw(p_nd)); }
  // gas combined
  Real krg=res.krg(Sg); Real kro=res.kro(Sg,Sw);
  return res.flux_scale()*k*(krg/(res.mug(p_nd)*res.Bg(p_nd)) + res.Rs(p_nd)*kro/(res.muo(p_nd)*res.Bo(p_nd)));
}
// Capillary-corrected phase pressure: pw = p - pcow(Sw), pg = p + pcgo(Sg), po = p
static Real phase_pressure(const ThreePhaseReservoir& res, Real p, Real Sg, Real Sw, int phase){
  if(phase==1) return p - res.pcow(Sw)/res.p_i(); // nd: pc/p_i
  if(phase==2) return p + res.pcgo(Sg)/res.p_i();
  return p;
}
static Real div_T_grad(const ThreePhaseReservoir& res, Real x, Real y,
  const std::function<std::tuple<Real,Real,Real>(Real,Real)>& pg_at, Real eps, int phase){
  auto getT=[&](Real xp, Real yp){ auto [p,Sg,Sw]=pg_at(xp,yp); return compute_T(res,xp,yp,p,Sg,Sw,phase); };
  auto getP=[&](Real xp, Real yp){ auto [p,Sg,Sw]=pg_at(xp,yp); return phase_pressure(res,p,Sg,Sw,phase); };
  Real ph=getP(x,y), pxp=getP(x+eps,y), pxm=getP(x-eps,y), pyp=getP(x,y+eps), pym=getP(x,y-eps);
  Real Th=getT(x,y), Txp=getT(x+eps,y), Txm=getT(x-eps,y), Typ=getT(x,y+eps), Tym=getT(x,y-eps);
  Real Txp_ =0.5*(Th+Txp), Txm_=0.5*(Th+Txm), Typ_=0.5*(Th+Typ), Tym_=0.5*(Th+Tym);
  Real fxp=Txp_*(pxp-ph)/eps, fxm=Txm_*(ph-pxm)/eps, fyp=Typ_*(pyp-ph)/eps, fym=Tym_*(ph-pym)/eps;
  return (fxp-fxm)/eps + (fyp-fym)/eps;
}

Real ThreePhaseReservoir::compute_oil_residual(Real x, Real y, Real t,
  const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const {
  auto [pt,Sgt,Swt]=nn(x,y,t); auto [pte,Sgte,Swte]=nn(x,y,t+eps_);
  Real Sot=1-Sgt-Swt, Sote=1-Sgte-Swte;
  Real acc = phi_*(Sote/Bo(pte)-Sot/Bo(pt))/eps_;
  auto pg=[&](Real xp, Real yp){ auto [p,Sg,Sw]=nn(xp,yp,t); return std::make_tuple(p,Sg,Sw); };
  Real div=div_T_grad(*this,x,y,pg,eps_,0);
  auto [pp,Sgp,Swp]=nn(producer_.x,producer_.y,t);
  auto [pi,Sgi,Swi]=nn(injector_.x,injector_.y,t);
  Real src=well_source(x,y,0, pp,Sgp,Swp, pi,Sgi,Swi);
  return acc - div + src;
}
Real ThreePhaseReservoir::compute_water_residual(Real x, Real y, Real t,
  const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const {
  auto [pt,Sgt,Swt]=nn(x,y,t); (void)Sgt; auto [pte,Sgte,Swte]=nn(x,y,t+eps_); (void)Sgte;
  Real acc = phi_*(Swte/Bw(pte)-Swt/Bw(pt))/eps_;
  auto pg=[&](Real xp, Real yp){ auto [p,Sg,Sw]=nn(xp,yp,t); return std::make_tuple(p,Sg,Sw); };
  Real div=div_T_grad(*this,x,y,pg,eps_,1);
  auto [pp,Sgp,Swp]=nn(producer_.x,producer_.y,t);
  auto [pi,Sgi,Swi]=nn(injector_.x,injector_.y,t);
  Real src=well_source(x,y,1, pp,Sgp,Swp, pi,Sgi,Swi);
  // aquifer influx at (x,y) using local p
  auto [p_loc, Sg_loc, Sw_loc]=nn(x,y,t); (void)Sg_loc; (void)Sw_loc;
  Real aq = aquifer_influx(x,y,p_loc);
  src -= aq; // influx is negative source (adds water)
  return acc - div + src;
}
Real ThreePhaseReservoir::compute_gas_residual(Real x, Real y, Real t,
  const std::function<std::tuple<Real,Real,Real>(Real,Real,Real)>& nn) const {
  auto [pt,Sgt,Swt]=nn(x,y,t); auto [pte,Sgte,Swte]=nn(x,y,t+eps_);
  Real Sot=1-Sgt-Swt, Sote=1-Sgte-Swte;
  Real acc = phi_*((Sgte/Bg(pte)+Rs(pte)*Sote/Bo(pte)) - (Sgt/Bg(pt)+Rs(pt)*Sot/Bo(pt)))/eps_;
  auto pg=[&](Real xp, Real yp){ auto [p,Sg,Sw]=nn(xp,yp,t); return std::make_tuple(p,Sg,Sw); };
  Real div=div_T_grad(*this,x,y,pg,eps_,2);
  auto [pp,Sgp,Swp]=nn(producer_.x,producer_.y,t);
  auto [pi,Sgi,Swi]=nn(injector_.x,injector_.y,t);
  Real src=well_source(x,y,2, pp,Sgp,Swp, pi,Sgi,Swi);
  return acc - div + src;
}
Real ThreePhaseReservoir::compute_bc_residual(Real x, Real y, Real t,
  const std::function<Real(Real,Real,Real)>& nn_p) const {
  if(math_abs(x)<1e-6) return (nn_p(x+eps_,y,t)-nn_p(x,y,t))/eps_;
  if(math_abs(x-1.0)<1e-6) return (nn_p(x,y,t)-nn_p(x-eps_,y,t))/eps_;
  if(math_abs(y)<1e-6) return (nn_p(x,y+eps_,t)-nn_p(x,y,t))/eps_;
  if(math_abs(y-1.0)<1e-6) return (nn_p(x,y,t)-nn_p(x,y-eps_,t))/eps_;
  return 0.0;
}
Real ThreePhaseReservoir::compute_ic_pressure(Real x, Real y) const {(void)x;(void)y; return 1.0;}
Real ThreePhaseReservoir::compute_ic_Sg(Real x, Real y) const {(void)x;(void)y; return 0.0;}
Real ThreePhaseReservoir::compute_ic_Sw(Real x, Real y) const {(void)x;(void)y; return 0.2;}
Real ThreePhaseReservoir::aquifer_influx(Real x, Real y, Real p_nd) const {
  if(!aquifer_.enabled) return 0.0;
  Real p_local = p_nd * p_i_;
  Real dp = aquifer_.p_aq - p_local;
  if(dp <= 0) return 0.0;
  // Fetkovich: q = J * dp  [STB/d] -> RB/d
  Real q_stb = aquifer_.J * dp;
  Real q_rb = q_stb * Bw_ref_;
  // distribute via Gaussian at aquifer location
  Real r2=(x-aquifer_.x)*(x-aquifer_.x)+(y-aquifer_.y)*(y-aquifer_.y);
  Real G = math_exp(-r2/(2*aquifer_.sigma_aq*aquifer_.sigma_aq))/(2*HAQL_PI_3P*aquifer_.sigma_aq*aquifer_.sigma_aq);
  return G * q_rb * inv_volume(); // 1/day influx (negative source = influx for water)
}

Real ThreePhaseReservoir::water_cut(Real Sw, Real Sg, Real p) const {
  Real krw=relperm_.krw(Sw);
  Real kro=relperm_.kro(Sg,Sw);
  Real denom = kro/muo(p) + krw/muw(p);
  if(denom<=0) return 0;
  return (krw/muw(p))/denom;
}
} // namespace haql
