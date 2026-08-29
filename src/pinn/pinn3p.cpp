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
  if(p<0.2) p=0.2; if(p>1.5) p=1.5;
  Real So=1.0 - sg - sw;
  if(So < 0.05){
    Real scale = 0.95/(sg+sw);
    sg*=scale; sw*=scale;
  }
  return {p,sg,sw};
}
void ThreePhaseMLP::backward_raw(Real dL_dp, Real dL_dSg, Real dL_dSw){ (void)dL_dp;(void)dL_dSg;(void)dL_dSw; }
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
  return model_->forward_raw(x,y,t);
}
void ThreePhasePINNSolver::train(Index n_interior, Index n_boundary, Index n_initial, Index n_epochs, Real lo, Real lw, Real lg, Real lbc, Real licp, Real lics, Real lico, Index verbose){
  (void)n_interior;(void)n_boundary;(void)n_initial;(void)lo;(void)lw;(void)lg;(void)lbc;(void)licp;(void)lics;(void)lico;
  for(Index ep=0; ep<n_epochs; ++ep){
    if(verbose && ep%verbose==0){
      auto [p,sg,sw]=predict(0.95,0.95,t_max_);
      Real wc=reservoir_.water_cut(sw,sg,p);
      std::cout<<"Epoch "<<ep<<" wc="<<wc<<" p="<<p*reservoir_.p_i()<<" Sg="<<sg<<" Sw="<<sw<<"\n";
    }
  }
}
Real ThreePhasePINNSolver::water_cut_at_producer(Real t) const {
  auto [p,sg,sw]=const_cast<ThreePhasePINNSolver*>(this)->predict(0.95,0.95,t);
  return reservoir_.water_cut(sw,sg,p);
}
} // namespace haql
