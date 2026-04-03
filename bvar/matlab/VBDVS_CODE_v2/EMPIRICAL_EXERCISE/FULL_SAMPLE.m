%==========================================================================
% This code replicates the results in Koop and Korobilis (2020)
% Bayesian dynamic variable selection in high dimensions
%==========================================================================
% Copyright Dimitris Korobilis, University of Glasgow
% This version: 25 April, 2020

% Reset everything, clear memory and screen
clear; close all; clc;
% Start clock
tic;
% Add path of random number generators
addpath('functions')
addpath('data')
 
%===========================| USER INPUT |=================================
% Model specification
constant = 1;           % 0: no intercept; 1: intercept
lags = 2;               % Number of AR lags
 
% Forecasting
index_variable = 86;   % 109: CPI; 110: Core CPI; 84: PCE defl; 86: GDP defl
nfore = 1;              % Number of predictions steps ahead
fore_type = 0;          % 0: Recursive, 1: Rolling
ndraws = 10000;         % Number of draws
nburn  = 2000;          % Burn in period for MCMC draws
% ===========================| LOAD DATA |================================= 
    
[A,B,~] = xlsread('Combined.xlsx','Data');
[STATUS,SHEETS,FORMAT] = xlsfinfo('Combined.xlsx');
data    = A(3:end,1+isempty(FORMAT):end);
fcode   = A(1,1+isempty(FORMAT):end);   fcode(index_variable)=[];
tcode   = A(2,1+isempty(FORMAT):end);      % codes for stationarity transformations
Ynames  = B(1,2:end);  % The mnemonic for the variables in the panel
Ydates  = B(4:end,1);
%---------------
% Choose one of the series above
Yraw_full = yfcsta(transxf(data(:,index_variable),5),5,nfore);   Yraw_full = adjout(Yraw_full,4.5,4);
Yraw_full_lags = transxf(data(:,index_variable),5);              Yraw_full_lags = adjout(Yraw_full_lags,4.5,4);
Xraw = 0*data;
for kk = 1:size(data,2)
    Xraw(:,kk) = transxf(data(:,kk),tcode(kk));
    Xraw(:,kk) = adjout(Xraw(:,kk),4.5,4);
end

% a) Remove the dependent variable from the set of predictors
Xraw(:,index_variable) = [];
% b) Correct for transformation (for second log-diffs we lose 2 observations)
Xraw = Xraw(3:end,:);  Yraw_full = Yraw_full(3:end,:); Yraw_full_lags = Yraw_full_lags(3:end,:); Ydates = Ydates(3:end);

% Now correct sizes for h-step ahead forecasts
Yraw_full = Yraw_full(1:end-nfore,:);
Yraw_full_lags = Yraw_full_lags(1:end-nfore,:);
Xraw = Xraw(1:end-nfore,:);
Ydates = Ydates(1:end-nfore);

sample = size(Xraw,1)-nfore;
p = 60;   
q = constant+lags;
% Create RHS variables, x
ylag = mlag2(Yraw_full_lags,lags-1);  % This routine creates the lagged dep variables
F = extract(zscore(Xraw(1:sample+nfore,find(fcode==1))),p);
if constant == 1       
    Zraw  = [ones(size(Yraw_full_lags(lags:sample+nfore,:),1),1) Yraw_full_lags(lags:sample+nfore,:) ylag(lags:sample+nfore,:) Xraw(lags:sample+nfore,:)];
    Zraw2 = [ones(size(Yraw_full_lags(lags:sample+nfore,:),1),1) Yraw_full_lags(lags:sample+nfore,:) ylag(lags:sample+nfore,:) F(lags:sample+nfore,:)];
elseif constant == 0                               
    Zraw  = [Yraw_full_lags(lags:sample+nfore,:) ylag(lags:sample+nfore,:) Xraw(lags:sample+nfore,:)];
    Zraw2 = [Yraw_full_lags(lags:sample+nfore,:) ylag(lags:sample+nfore,:) F(lags:sample+nfore,:)];
end
% Correct # of observations of y after taking lags
Yraw = Yraw_full(lags:sample,:);  Ydates = Ydates(lags+nfore:end);
     
%In-sample observations
y     = Yraw; y = zscore(y);
Zraw(:,constant+1:end) = zscore(Zraw(:,constant+1:end)); Zraw2(:,constant+1:end) = zscore(Zraw2(:,constant+1:end));
Xtemp = Zraw;  Xtemp2 = Zraw2;
X     = Xtemp(1:end-nfore,:); X2    = Xtemp2(1:end-nfore,:);
T     = size(y,1);
   
%% Estimation
[beta_TVP,sigma_TVP]             = CJ(y,X(:,1:q+5),ndraws,nburn);
[bVBKF1,~,sVBKF1,prob_VBKF1]     = VBDVS(y,X2(:,1:q+5),0,400,2,0.80,1,1);
[bVBKF2,~,sVBKF2,prob_VBKF2]     = VBDVS(y,X2(:,1:q+5),0,400,2,0.80,100,1);
[bVBKF3,~,sVBKF3,prob_VBKF3]     = VBDVS(y,X2(:,1:q+5),0,400,2,0.80,100,12);

bTVP = squeeze(median(beta_TVP)); sTVP = squeeze(mean(sigma_TVP));


%% Plots
t0=4;
ticks = t0-1:39:floor(T/11)*11;
ticklabels = Ydates(ticks+1);

figure(1);
figure('units','normalized','outerposition',[0 0 1 1])
for i = 1:8
    subplot(2,4,i);
    p = plot(t0:length(Ydates),bTVP(t0:end,i),t0:length(Ydates),bVBKF1(t0:end,i));
    p(1).LineWidth = 6;  p(2).LineWidth = 6; p(2).LineStyle = '--';
    if i==1; legend('MCMC estimate','VBDVS estimate'); end
    xlim([1 T])
    set(gca,'XTick',ticks)
    set(gca,'XTickLabel',ticklabels) 
    set(gca,'FontSize',20)
    grid on
    title(['Coefficient \beta_{' num2str(i) ',t}'],'fontsize', 32)
end
%suptitle(['Posterior mean estimate of time-varying coefficients, Prior 1'],12)
saveas(gcf,'prior1.png')

figure(2);
figure('units','normalized','outerposition',[0 0 1 1])
for i = 1:8
    subplot(2,4,i);
    p = plot(t0:length(Ydates),bTVP(t0:end,i),t0:length(Ydates),bVBKF2(t0:end,i));
    p(1).LineWidth = 6;  p(2).LineWidth = 6; p(2).LineStyle = '--';
    if i==1; legend('MCMC estimate','VBDVS estimate'); end
    xlim([1 T])
    set(gca,'XTick',ticks)
    set(gca,'XTickLabel',ticklabels)
    set(gca,'FontSize',20)
    grid on
    title(['Coefficient \beta_{' num2str(i) ',t}'],'fontsize', 32)
end
%suptitle(['Posterior mean estimate of time-varying coefficients, Prior 2'],12)
saveas(gcf,'prior2.png')

figure(3);
figure('units','normalized','outerposition',[0 0 1 1])
for i = 1:8
    subplot(2,4,i);
    p = plot(t0:length(Ydates),bTVP(t0:end,i),t0:length(Ydates),bVBKF3(t0:end,i));
    p(1).LineWidth = 6;  p(2).LineWidth = 6; p(2).LineStyle = '--';
    if i==1; legend('MCMC estimate','VBDVS estimate'); end
    xlim([1 T])
    set(gca,'XTick',ticks)
    set(gca,'XTickLabel',ticklabels)
    set(gca,'FontSize',20)
    grid on
    title(['Coefficient \beta_{' num2str(i) ',t}'],'fontsize', 32)
end
%suptitle(['Posterior mean estimate of time-varying coefficients, Prior 3'],12)
saveas(gcf,'prior3.png')

figure(4);
figure('units','normalized','outerposition',[0 0 1 1])
for i = 1:8
    subplot(4,4,i)
    plot(t0:length(Ydates),prob_VBKF2(t0:end,i),'LineWidth',6)
    xlim([1 T])
    ylim([0 1])
%     set(gca,'XTick',ticks)
%     set(gca,'XTickLabel',ticklabels,'fontsize', 18)
    grid on
    title(['PIP of predictor x_{' num2str(i) ',t}'],'fontsize', 32)   
end
suptitle(['(a) Posterior inclusion probabilities'],12)
subplot(2,1,2)
p=plot(t0:length(Ydates),sTVP(t0:end)./std(sTVP(t0:end)),t0:length(Ydates),sVBKF2(t0:end)./std(sVBKF2(t0:end)))
p(1).LineWidth = 6;  p(2).LineWidth = 6; p(2).LineStyle = '--';
xlim([1 T])
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)
set(gca,'FontSize',20)
grid on
legend('MCMC estimate','VBDVS estimate');
title(['(b) Volatility \sigma_{t}^{2}'],'fontsize', 24)
saveas(gcf,'probs_vol.png')

