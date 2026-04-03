% MONTE_CARLO.m           Code to replicate Monte Carlo results in Section 4 of Koop
%                         and Korobilis (2020) "Bayesian dynamic variable selection
%                         in high dimensions"
% ---------------------------------------------------------------------------------------------
% Written by Dimitris Korobilis
% University of Glasgow
% This version: 05 May 2020
% ---------------------------------------------------------------------------------------------

clear; clc; close all;

addpath('functions')
addpath('DGPs')

%% Preliminaries
nMC = 5;          % Number of Monte Carlo iterations
T   = 200;          % Number of observations to generate
p   = 20;           % Number of predictors to generate

% Specify here parameters to input to DGP
s = ones(T,p); s(round(T/3):end,1)=0; s(round(T/2):end,3)=0; s(1:round(T/2),4)=0; s(:,5:end)=0;
theta0 = [-1.7, 2.9, 1.4, -2.3,zeros(1,p-4)]; mu = s(1,:).*theta0;
param.s = s; param.theta0=theta0; param.sigma0 = .1; param.mu = mu; 

% Storage matrices
BETA   = zeros(nMC,T,p,4);
SIGMA  = zeros(nMC,T,4);
TVPROB = zeros(nMC,T,p);
Etimes = zeros(nMC,3);
%% Run MC iterations
for iMC = 1:nMC
    disp(['This is iteration ' num2str(iMC)]);
    %% Generate data
    [y,x,s_sim,theta_sim,beta_sim,sigma_sim] = sptvpsv_reg_dgp(T,p,param);
    
    %% Estimate
    [T, p] = size(x);
    BETA(iMC,:,:,1) = beta_sim; SIGMA(iMC,:,1) = sigma_sim;
    
    % 1) Obtain Variational Bayes estimates of TVP regression
    tic;
    [beta_VBDVS,~,sigma_VBDVS,tau_VBDVS] = VBDVS_MONTE_CARLO(y,x,0,100,2,.8,25,12);
    t_vb_dvs = toc; 
    BETA(iMC,:,:,2) = beta_VBDVS; SIGMA(iMC,:,2) = sigma_VBDVS; TVPROB(iMC,:,:) = tau_VBDVS;
    
    % 2) Obtain DSS estimates of TVP regression
    tic; 
    [beta_DSS,theta,pstar] = EM_DSS_MONTE_CARLO(y,x,0,0.98,10*(1 - 0.98.^2),0.9,round(rand(size(x'))),1e-3,0.92);
    t_dss = toc; 
    BETA(iMC,:,:,3) = beta_DSS;
    
    % 3) Obtain MCMC estimates of TVP regression
    tic;
    [beta_MCMC,~] = CJ(y,x,1000,500);
    t_mcmc=toc;
    BETA(iMC,:,:,4) = squeeze(mean(beta_MCMC));
 
    Etimes(iMC,:) = [t_vb_dvs, t_dss, t_mcmc];
end

% Calculate MSD statistic
MSD   = (BETA - repmat(BETA(:,:,:,1),1,1,1,4)).^2;
MMSD  = squeeze(median(MSD));
MMSD2 = reshape(MMSD,T*p,4);
disp(nMC*mean(MMSD2)');

% Save results on disk
save(sprintf('%s_%g_%g.mat','MONTE_CARLO',T,p),'-mat');
