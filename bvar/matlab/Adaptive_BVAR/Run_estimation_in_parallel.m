function [Y_forc_mat,msfe,msfe_ALL,PL,B_mat,SIGMA_mat,PIPB_mat,PIPC_mat] = Run_estimation_in_parallel(Y,VAR_size,stdata,p,delta,lambda,theta,V_prior,lambda_bmj,a_pr,b_pr,RP_type,n_psi,apply_bcr,weight_scheme,cov_comp,sparsity,h,ndraws,series_to_eval,irep)

[~,M] = size(Y);
Y_forc_mat = NaN(h,size(Y,2),17);
B_mat      = NaN(size(Y,2)*p+1,size(Y,2),17);
SIGMA_mat  = NaN(size(Y,2),size(Y,2),17);
PIPB_mat   = NaN(size(Y,2)*p+1,size(Y,2),17);
PIPC_mat   = NaN(size(Y,2),size(Y,2),17);

% =============================| ESTIMATION METHODS
% 1) ***** SSBCVAR *****
% Case 1a): Normal-Gamma with Minnesota moments
tic;
[ssbcvar1,B_mat(:,:,1),SIGMA_mat(:,:,1),C_post,PIPB_mat(:,:,1),PIPC_mat(:,:,1)] = SSBCVAR(Y(1:irep,:),stdata,p,delta,lambda,theta,V_prior,lambda_bmj,4,1,a_pr,b_pr,h,ndraws);
[~,msfe(:,:,1),msfe_ALL(:,:,1),PL(:,:,1)] = forecast_stats(Y(irep+1:irep+h,:),ssbcvar1,h,series_to_eval,ndraws);
Y_forc_mat(:,:,1) = squeeze(mean(ssbcvar1,1));
toc;

% Case 1b): Spike and Slab with Minnesota moments
tic;
[ssbcvar2,B_mat(:,:,2),SIGMA_mat(:,:,2),C_post,PIPB_mat(:,:,2),PIPC_mat(:,:,2)] = SSBCVAR(Y(1:irep,:),stdata,p,delta,0.1,theta,V_prior,lambda_bmj,2,1,a_pr,b_pr,h,ndraws);
[~,msfe(:,:,2),msfe_ALL(:,:,2),PL(:,:,2)] = forecast_stats(Y(irep+1:irep+h,:),ssbcvar2,h,series_to_eval,ndraws);
Y_forc_mat(:,:,2) = squeeze(mean(ssbcvar2,1));
toc;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Case 1c): Normal-Gamma 
tic;
[ssbcvar1,B_mat(:,:,3),SIGMA_mat(:,:,3),C_post,PIPB_mat(:,:,3),PIPC_mat(:,:,3)] = SSBCVAR(Y(1:irep,:),stdata,p,delta,lambda,theta,V_prior,lambda_bmj,6,1,a_pr,b_pr,h,ndraws);
[~,msfe(:,:,3),msfe_ALL(:,:,3),PL(:,:,3)] = forecast_stats(Y(irep+1:irep+h,:),ssbcvar1,h,series_to_eval,ndraws);
Y_forc_mat(:,:,3) = squeeze(mean(ssbcvar1,1));
toc;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clc;
