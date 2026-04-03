% Written by Dimitris Korobilis
% University of Glasgow
% This version: 05 May 2020
% ---------------------------------------------------------------------------------------------

clear; clc; close all;

addpath('functions')
addpath('DGPs')

%% Preliminaries
nMC = 100;          % Number of Monte Carlo iterations
T   = 200;          % Number of observations to generate
p   = 200;           % Number of predictors to generate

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
    [beta_VB_DVS,~,sigma_VB_DVS,tau_DVS] = VBDVS_MONTE_CARLO(y,x,0,100,2,.8,25,12);
    t_vb_dvs = toc; 
    BETA(iMC,:,:,2) = beta_VB_DVS; SIGMA(iMC,:,2) = sigma_VB_DVS; TVPROB(iMC,:,:) = tau_DVS;
end

% Plot time-varying probabilities
probs=squeeze(mean(TVPROB));
figure; 
for i=1:20
    subplot(5,4,i);
    plot(probs(:,i),'LineWidth',3);
    ylim([0 1]);
    grid on;
    j = num2str(i);
    title(['Probability \pi_{' j ',t}'])
end
suptitle(['Time-varying inclusion probabilities'],0)

% Plot time-varying parameter estimates
beta_median = squeeze(median(BETA));
beta_high   = squeeze(quantile(BETA,0.84));
beta_low    = squeeze(quantile(BETA,0.16));
figure; 
for i=1:20
    subplot(5,4,i);
    p1=shadedplot(1:T,squeeze(beta_low(:,i,2))',squeeze(beta_high(:,i,2))',[0.8 0.8 0.8],[0.8 0.8 0.8]);
    hold all
    p2=plot(squeeze(beta_median(:,i,2)),'LineWidth',3,'Color',[0, 1, 0]);
    p3=plot(squeeze(beta_median(:,i,1)),'LineWidth',3,'LineStyle','--','Color',[0, 0, 0]);
    grid on;
    if i == 1
        legend([p2,p3],{'DVS';'True'})
    end
    j = num2str(i);
    title(['Coefficient \beta_{' j ',t}'])
end
suptitle(['Time-varying coefficient estimates'],0)
