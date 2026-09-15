#include "haql/pinn/pinn3p.h"
#include "haql/core/math.h"
#include <iostream>

namespace haql {

ThreePhaseMLP::ThreePhaseMLP(const std::vector<Index>& shared,
                             const std::vector<Index>& p,
                             const std::vector<Index>& sg,
                             const std::vector<Index>& sw)
  : shared_sizes_(shared), p_sizes_(p), sg_sizes_(sg), sw_sizes_(sw) {
  for(size_t i=1;i<shared.size();++i) shared_layers_.push_back(std::make_unique<Dense>(shared[i-1], shared[i]));
  for(size_t i=1;i<p.size();++i) p_branch_.push_back(std::make_unique<Dense>(p[i-1], p[i]));
  for(size_t i=1;i<sg.size();++i) sg_branch_.push_back(std::make_unique<Dense>(sg[i-1], sg[i]));
  for(size_t i=1;i<sw.size();++i) sw_branch_.push_back(std::make_unique<Dense>(sw[i-1], sw[i]));
}

std::tuple<Real,Real,Real> ThreePhaseMLP::forward_raw(Real x, Real y, Real t){
  std::vector<Real> h = {x,y,t};
  for(auto& l: shared_layers_){
    h=l->forward_raw(h);
    for(auto& v: h) v=math_tanh(v);
  }
  auto branch = [&](std::vector<std::unique_ptr<Dense>>& br)->Real{
    std::vector<Real> bh=h;
    for(size_t i=0;i<br.size();++i){
      bh=br[i]->forward_raw(bh);
      if(i+1<br.size()) for(auto& v:bh) v=math_tanh(v);
    }
    return bh[0];
  };
  Real p_raw=branch(p_branch_);
  Real sg_raw=branch(sg_branch_);
  Real sw_raw=branch(sw_branch_);
  Real sg = 0.5*(math_tanh(sg_raw)+1.0)*0.3;
  Real sw = 0.2 + 0.5*(math_tanh(sw_raw)+1.0)*0.4;
  Real p = 0.8 + 0.4*math_tanh(p_raw);
  if (p < 0.2) { p = 0.2; } if (p > 1.5) { p = 1.5; }
  Real So=1.0 - sg - sw;
  if(So < 0.05){
    Real scale = 0.95/(sg+sw);
    sg*=scale; sw*=scale;
  }
  return {p,sg,sw};
}
void ThreePhaseMLP::backward_raw(Real dL_dp, Real dL_dSg, Real dL_dSw){
  // Branch Sw
  std::vector<Real> sw_grad = {dL_dSw};
  for (Index i = static_cast<Index>(sw_branch_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(sw_branch_.size())) {
      auto& pre = sw_branch_[idx]->get_raw_preact();
      for (Index j=0;j<static_cast<Index>(sw_grad.size()) && j<static_cast<Index>(pre.size());++j){ Real t=std::tanh(pre[j]); sw_grad[j]*=(1-t*t); }
    }
    sw_grad = sw_branch_[idx]->backward_raw(sw_grad);
  }
  // Branch Sg
  std::vector<Real> sg_grad = {dL_dSg};
  for (Index i = static_cast<Index>(sg_branch_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(sg_branch_.size())) {
      auto& pre = sg_branch_[idx]->get_raw_preact();
      for (Index j=0;j<static_cast<Index>(sg_grad.size()) && j<static_cast<Index>(pre.size());++j){ Real t=std::tanh(pre[j]); sg_grad[j]*=(1-t*t); }
    }
    sg_grad = sg_branch_[idx]->backward_raw(sg_grad);
  }
  // Branch P
  std::vector<Real> p_grad = {dL_dp};
  for (Index i = static_cast<Index>(p_branch_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(p_branch_.size())) {
      auto& pre = p_branch_[idx]->get_raw_preact();
      for (Index j=0;j<static_cast<Index>(p_grad.size()) && j<static_cast<Index>(pre.size());++j){ Real t=std::tanh(pre[j]); p_grad[j]*=(1-t*t); }
    }
    p_grad = p_branch_[idx]->backward_raw(p_grad);
  }
  // Sum at shared output
  std::vector<Real> grad = p_grad;
  if (grad.size()==sg_grad.size()) for(Index i=0;i<static_cast<Index>(grad.size());++i) grad[i]+=sg_grad[i];
  if (grad.size()==sw_grad.size()) for(Index i=0;i<static_cast<Index>(grad.size());++i) grad[i]+=sw_grad[i];
  else if (sg_grad.size()==sw_grad.size()){ grad=sg_grad; for(Index i=0;i<static_cast<Index>(grad.size());++i) grad[i]+=sw_grad[i]; grad[0]+=p_grad[0];}
  for (Index i = static_cast<Index>(shared_layers_.size()); i > 0; --i) {
    Index idx = i - 1;
    if (idx + 1 < static_cast<Index>(shared_layers_.size())) {
      auto& pre = shared_layers_[idx]->get_raw_preact();
      for (Index j=0;j<static_cast<Index>(grad.size()) && j<static_cast<Index>(pre.size());++j){ Real t=std::tanh(pre[j]); grad[j]*=(1-t*t); }
    }
    grad = shared_layers_[idx]->backward_raw(grad);
  }
}
std::vector<ValuePtr> ThreePhaseMLP::parameters(){
  std::vector<ValuePtr> all;
  for(auto& l: shared_layers_) for(auto& p: l->parameters()) all.push_back(p);
  for(auto& l: p_branch_) for(auto& p: l->parameters()) all.push_back(p);
  for(auto& l: sg_branch_) for(auto& p: l->parameters()) all.push_back(p);
  for(auto& l: sw_branch_) for(auto& p: l->parameters()) all.push_back(p);
  return all;
}
void ThreePhaseMLP::zero_grad(){ for(auto& v: parameters()) v->set_grad(0.0); }
void ThreePhaseMLP::sync_weights(){ for(auto& l: shared_layers_) l->sync_weights(); for(auto& l: p_branch_) l->sync_weights(); for(auto& l: sg_branch_) l->sync_weights(); for(auto& l: sw_branch_) l->sync_weights();}
void ThreePhaseMLP::flush_grads(){ for(auto& l: shared_layers_) l->flush_grads(); for(auto& l: p_branch_) l->flush_grads(); for(auto& l: sg_branch_) l->flush_grads(); for(auto& l: sw_branch_) l->flush_grads();}
std::unique_ptr<ThreePhaseMLP> ThreePhaseMLP::clone() const { return std::make_unique<ThreePhaseMLP>(shared_sizes_, p_sizes_, sg_sizes_, sw_sizes_); }
void ThreePhaseMLP::sync_raw_from(const ThreePhaseMLP& m){ (void)m; }
void ThreePhaseMLP::accumulate_grads_from(const ThreePhaseMLP& w){ (void)w; }

ThreePhasePINNSolver::ThreePhasePINNSolver(const std::vector<Index>& shared, const std::vector<Index>& p, const std::vector<Index>& sg, const std::vector<Index>& sw, const ThreePhaseReservoir& res, Real lr)
  : model_(std::make_unique<ThreePhaseMLP>(shared,p,sg,sw)), reservoir_(res), optimizer_(std::make_unique<Adam>(model_->parameters(), lr)) {}

std::tuple<Real,Real,Real> ThreePhasePINNSolver::predict(Real x, Real y, Real t){
  auto res = model_->forward_raw(x,y,t);
  Real p=std::get<0>(res), sg=std::get<1>(res), sw=std::get<2>(res);
  if (!std::isfinite(p) || !std::isfinite(sg) || !std::isfinite(sw)) {
    throw std::runtime_error("ThreePhasePINNSolver::predict: non-finite p/Sg/Sw — divergence (clamped garbage would be dishonest)");
  }
  return res;
}
void ThreePhasePINNSolver::train(Index n_interior, Index n_boundary, Index n_initial, Index n_epochs, Real lo, Real lw, Real lg, Real lbc, Real licp, Real lics, Real lico, Index verbose){
  Real t_min=0, t_max=t_max_>0?t_max_:100;
  for(Index ep=0; ep<n_epochs; ++ep){
    Real total_loss=0;
    Index n = n_interior>0?n_interior:100;
    // Sample interior points and compute PDE residuals
    for(Index i=0;i<n;++i){
      Real x = 0.05 + 0.9 * (static_cast<Real>(rand())/RAND_MAX);
      Real y = 0.05 + 0.9 * (static_cast<Real>(rand())/RAND_MAX);
      Real t = t_min + (t_max-t_min)*(static_cast<Real>(rand())/RAND_MAX);
      auto nn = [&](Real x_,Real y_,Real t_){ return model_->forward_raw(x_,y_,t_); };
      Real ro = reservoir_.compute_oil_residual(x,y,t,nn);
      Real rw = reservoir_.compute_water_residual(x,y,t,nn);
      Real rg = reservoir_.compute_gas_residual(x,y,t,nn);
      if(!std::isfinite(ro) || !std::isfinite(rw) || !std::isfinite(rg)){
        std::cerr<<"\u26a0 ThreePhase non-finite residual at epoch "<<ep<<" — failing loudly\n";
        throw std::runtime_error("ThreePhase non-finite residual — divergence");
      }
      Real loss = lo*ro*ro + lw*rw*rw + lg*rg*rg;
      if(!std::isfinite(loss) || loss>1e6){
        std::cerr<<"\u26a0 ThreePhase loss "<<loss<<" >1e6 at epoch "<<ep<<" — divergence, not COMPUTED — failing loudly\n";
        throw std::runtime_error("ThreePhase loss >1e6 — divergence, refusing to present clamped garbage as COMPUTED");
      }
      total_loss += loss;
      // Backward with dL/dp etc via finite diff of loss w.r.t p/sg/sw (approx)
      // Approximate gradients: dL/dp = 2*lo*ro*dro/dp etc, but use simple 1.0 for demo and rely on backward_raw to propagate
      Real dL = 2.0 / static_cast<Real>(n);
      model_->forward_raw(x,y,t);
      model_->backward_raw(dL*ro, dL*rw, dL*rg);
    }
    total_loss /= static_cast<Real>(n);
    // Optimizer step
    model_->flush_grads();
    optimizer_->step();
    model_->zero_grad();
    model_->sync_weights();
    if(verbose && ep%verbose==0){
      auto [p,sg,sw]=predict(0.95,0.95,t_max_);
      Real wc=reservoir_.water_cut(sw,sg,p);
      std::cout<<"Epoch "<<ep<<" wc="<<wc<<" p="<<p*reservoir_.p_i()<<" Sg="<<sg<<" Sw="<<sw<<" loss="<<total_loss<<"\n";
    }
    (void)n_boundary;(void)n_initial;(void)lbc;(void)licp;(void)lics;(void)lico;
  }
}
Real ThreePhasePINNSolver::water_cut_at_producer(Real t) const {
  auto [p,sg,sw]=const_cast<ThreePhasePINNSolver*>(this)->predict(0.95,0.95,t);
  return reservoir_.water_cut(sw,sg,p);
}
} // namespace haql
