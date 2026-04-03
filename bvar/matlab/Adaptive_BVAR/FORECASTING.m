
% This code does forecasting using SSBCVAR and all competing methods for large VARs
clear;
clc;
addpath('functions')
addpath('data')

%% Preliminaries
VAR_size = 'MEDIUM';
H = 8;
p = 5;
ndraws = 1;
series_to_eval = 1:7;
date_forc_start = '1/1/1985';

% settings for SSBCRVAR + BCTRVAR
stdata        = 1;    % 0: do nothing; 1: standardize data; 
lambda_bmj    = [0.01:0.02:0.5]; % Shrinkage hyperparameter (or grid) for beta_mj parameters

% Setting for Gamma prior on lambda_j
a_pr = 0.1; 
b_pr = 2; % Mean of Gamma is a_pr/b_pr, Variance is a_pr/b_pr^2

% Setting for Minnesota priors, common to all algorithm using this prior
delta         = 0.9;
lambda        = 0.1;
theta         = [];
V_prior       = 10;

% settings for BCTRVAR
RP_type       = 6;  % Random projection type
n_psi         = 20; % Number of random projections
apply_bcr     = 3;  % 1:everywhere; 2:intercepts excluded; 3: intercepts and first own lags excluded
weight_scheme = 2;  % 1: 1/N; 2: BIC for whole VAR; 3: equation-by-equation BIC
cov_comp      = 0;  % 0: Don't include covariance matrix terms; 1: Include cov matrix terms
sparsity      = 0;

run_in_tasks   = 'no';  %'yes' or 'no'


%% Prepare data
[Y,series,dates]=Prepare_data(VAR_size);
[yy,mm,dd]=datevec(dates,'dd/mm/yyyy');
dates=datenum(yy,mm,dd);
[T,M] = size(Y);
T_thres = min(find(dates>=datenum(date_forc_start)));

% This prior hyperparameter controls the additional shrinkage on the other
% variables' lags of the Minnesota priors
if isempty(theta)
    if M<11
        theta = 0.1;
    elseif M<21
        theta = 0.01;
    elseif M<51
        theta = 0.001;
    else
        theta = 0.0001;
    end
end
% matrices to save forecast statistics
est_meth   = [{'SSBCVAR (Minnesota prior, Calibrated)'},{'SSBCVAR (Minnesota prior, Grid)'},{'SSBCVAR (Minnesota prior, Posterior)'}]';
numT       = T-H - T_thres + 1;
numSerToEv = length(series_to_eval);
msfe       = NaN(numT,numSerToEv,H,numel(est_meth));
msfe_ALL   = NaN(numT,M,H,numel(est_meth));
PL         = NaN(numT,numSerToEv,H,numel(est_meth));
Yforc      = NaN(numT,M,H,numel(est_meth));
B_mat      = NaN(numT,M*p+1,M,numel(est_meth));
SIGMA_mat  = NaN(numT,M,M,numel(est_meth));
PIPB_mat   = NaN(numT,M*p+1,M,numel(est_meth));
PIPC_mat   = NaN(numT,M,M,numel(est_meth));

%% Run estimation and forecasts  
for irep = T_thres:T-H      
    disp(['Iteration ',num2str(irep-T_thres+1),' of ',num2str(T-H-T_thres+1)]);
    disp('   ')
    [this_Y_forc,this_msfe,this_msfe_ALL,this_PL,this_B_mat,this_SIGMA_mat,this_PIPB_mat,this_PIPC_mat] = Run_estimation_in_parallel(Y,VAR_size,stdata,p,delta,lambda,theta,V_prior,lambda_bmj,a_pr,b_pr,RP_type,n_psi,apply_bcr,weight_scheme,cov_comp,sparsity,H,ndraws,series_to_eval,irep);
    for j=1:numel(est_meth)
        msfe(irep-T_thres+1,:,:,j) = this_msfe(:,:,j)';
        msfe_ALL(irep-T_thres+1,:,:,j) = this_msfe_ALL(:,:,j)';
        PL(irep-T_thres+1,:,:,j) = this_PL(:,:,j)';
        Yforc(irep-T_thres+1,:,:,j) = this_Y_forc(:,:,j)';
        B_mat(irep-T_thres+1,:,:,j) = this_B_mat(:,:,j);
        SIGMA_mat(irep-T_thres+1,:,:,j) = this_SIGMA_mat(:,:,j);
        PIPB_mat(irep-T_thres+1,:,:,j) = this_PIPB_mat(:,:,j);
        PIPC_mat(irep-T_thres+1,:,:,j) = this_PIPC_mat(:,:,j);
    end
end

save([pwd,'/Output/',sprintf('%s_%s_%g_%g.mat','FORE',VAR_size,stdata,lambda)],'Y','Yforc','H','msfe*','PL*','B_mat','SIGMA_mat','PIPB_mat','PIPC_mat','-mat');
