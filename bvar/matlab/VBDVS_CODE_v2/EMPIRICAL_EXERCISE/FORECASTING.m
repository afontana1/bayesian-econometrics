%==========================================================================
% This code replicates the forecasting results in Koop and Korobilis (2020)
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
index_variable = 109;   % 109: CPI; 110: Core CPI; 84: PCE defl; 86: GDP defl
nfore = 12;              % Number of predictions steps ahead
fore_type = 0;          % 0: Recursive, 1: Rolling
ndraws = 5000;          % Number of draws
nburn  = 1000;          % Burn in period for MCMC draws
% ===========================| LOAD DATA |================================= 
    
[A,B,~] = xlsread('Combined.xlsx','Data');
[STATUS,SHEETS,FORMAT] = xlsfinfo('Combined.xlsx');
data    = A(3:end,1+isempty(FORMAT):end);
fcode   = A(1,1+isempty(FORMAT):end);   fcode(index_variable)=[];
tcode   = A(2,1+isempty(FORMAT):end);      % codes for stationarity transformations
Ynames  = B(1,2:end);  % The mnemonic for the variables in the panel
Ydates  = B(4:end,1);

%---------------
% Start with  first_per% of observations for first period forecast
first_per = 0.5;
T_full    = (size(data,1)-2-nfore) - nfore;
T_thres   = round(first_per*T_full); 
anumber   = T_full-T_thres+1;

MSFE  = zeros(anumber,13);
MAFE  = zeros(anumber,13);
logPL = zeros(anumber,13);
 
% Choose one of the series above
% Yraw_full = transxf(data(:,index_variable),5); Yraw_full(1:end-nfore) = Yraw_full(nfore+1:end);
Yraw_full = yfcsta(transxf(data(:,index_variable),5),5,nfore);      Yraw_full = adjout(Yraw_full,4.5,4);
Yraw_full_lags = transxf(data(:,index_variable),5);                 Yraw_full_lags = adjout(Yraw_full_lags,4.5,4);
Xraw = 0*data;
for kk = 1:size(data,2)
    Xraw(:,kk) = transxf(data(:,kk),tcode(kk));
    Xraw(:,kk) = adjout(Xraw(:,kk),4.5,4);
end

% a) Remove the dependent variables from the set of predictors
Xraw(:,index_variable) = [];
% b) Correct for transformation (for second log-diffs we lose 2 observations)
Xraw = Xraw(3:end,:);  Yraw_full = Yraw_full(3:end,:); Yraw_full_lags = Yraw_full_lags(3:end,:); Ydates = Ydates(3:end);
 
% Now correct sizes for h-step ahead forecasts
Yraw_full = Yraw_full(1:end-nfore,:);
Yraw_full_lags = Yraw_full_lags(1:end-nfore,:);
Xraw = Xraw(1:end-nfore,:);
Ydates = Ydates(1:end-nfore);

for sample = T_thres:T_full
    disp('     ')
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )
    disp(['Variable you are forecasting is ' char(Ynames(index_variable)) ' which is number ' num2str(index_variable)])           
     
    if fore_type == 0 % Recursive forecasts
        roll = 1;
    elseif fore_type == 1 % Rolling forecasts         
        roll = sample-99; 
    end
     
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
    Yraw = Yraw_full(lags:sample,:);
     
    %In-sample observations
    y     = Yraw(roll:end,:); ss = std(y); mm = mean(y); y = zscore(y);
    Zraw(:,1+constant:end) = zscore(Zraw(:,1+constant:end)); Zraw2(:,1+constant:end) = zscore(Zraw2(:,1+constant:end));
    Xtemp = Zraw(roll:end,:);  Xtemp2 = Zraw2(roll:end,:);
    X     = Xtemp(1:end-nfore,:); X2    = Xtemp2(1:end-nfore,:);
    T     = size(y,1);
       
    %Out-of-sample observations
    Yraw_fore = Yraw_full(sample+nfore,:);
    X_fore    = Xtemp(end,:);  X_fore2   = Xtemp2(end,:);
   
    %% Estimation
    % 1) Models with no predictors (just AR terms)
    [beta_ARp,sigma_ARp]             = OLS(X(:,1:q),y);
    [y_f_KP]                         = KP_PPT(y,X(:,1:q),X_fore(:,1:q),1,ndraws,nburn);              % Koop and Potter (2007) RESTUD
    [beta_UCSV,sigma_UCSV]           = TVP_UCSV(y,ndraws,nburn);                                     % UC-SV
    [beta_TVPAR,sigma_TVPAR]         = CJ(y,X(:,1:q),ndraws,nburn);                                 % TVP-AR
    
    % 2) Models with predictors    
    % a\ regressions with 5 factors
    [beta_FAC5,sigma_FAC5]           = OLS(X2(:,1:(q+5)),y);                                         % Simple OLS with fixed 5 factors
    [beta_BAG,sigma_BAG]             = BAGGING(X2(:,2:q+5),y,1000);                                  % Breiman (1996, Machine Learning) Bootstrap Aggregation (Bagging)
    if length(beta_BAG)<q+5
       while length(beta_BAG)<q+5
           [beta_BAG,sigma_BAG]      = BAGGING(X2(:,2:q+5),y,1000);
       end
    end
    gprMdl                           = fitrgp(X2(:,2:q+5),y,'Basis','linear','Optimizer','QuasiNewton','verbose',1,'FitMethod','exact','PredictMethod','exact'); [ypred,ysd] = predict(gprMdl,X_fore2(2:q+5));     % Gaussian Process Regression    
    [y_hat_TVPDMA,sigma_TVPDMA,~]    = TVP_DMA(y,X2(:,1:q+5),X_fore2(:,1:q+5),lags);                 % Koop and Korobilis (2012) IER
    [y_hat_TVPTVD]                   = TVP_TVD(y,X2(:,1:q+5),X_fore2(:,1:q+5),0,ndraws/2,nburn);     % Chan et al (2012) JBES
    [beta_TVPTVS,sigma_TVPTVS]       = TVP_TVS(y,X2(:,1:q+5),0.1,0.1,200,100);                % Kalli+Griffin (2014) JoE     
    [beta_VBKF1,~,sigma_VBKF1,~]     = VBDVS(y,X2(:,1:q+5),q-1,100,2,0.80,100,1);
    
    % c\ regressions with many factors
    [beta_SSVS,~,sigma_SSVS,~]       = SSVS(X2,y,ndraws,nburn);                                      % George and McCulloch (1993, JASA) Bayesian Stochastic Search Variable Selection
    [B,FitInfo]                      = lasso(X2,y,'Alpha',0.75,'CV',10);  beta_ELN = B(:,FitInfo.IndexMinMSE); sigma_ELN = sum((y-X2*beta_ELN).^2)./(T-sum(beta_ELN~=0));     % Zou and Hastie (2005, JRSSB) Elastic Net            
    [beta_VBKF2,~,sigma_VBKF2,~]     = VBDVS(y,X2,q-1,100,2,0.80,100,12);
    
    % d\ regressions with many predictors 
    [B2,FitInfo2]                    = lasso(X,y,'Alpha',0.75,'CV',10);  beta_ELN2 = B2(:,FitInfo2.IndexMinMSE); sigma_ELN2 = sum((y-X*beta_ELN2).^2)./(T-sum(beta_ELN2~=0));     % Zou and Hastie (2005, JRSSB) Elastic Net            
    [~,~,~,~,beta_PLS]               = plsregress(X(:,2:end),y,5);  sigma_PLS = sum((y-X*beta_PLS).^2)./(T-5+1);      % Partial Least Squares using SIMPLS
    [beta_VBKF3,~,sigma_VBKF3,~]     = VBDVS(y,X,q-1,100,2,0.80,100,100);
    
                   
    %% Forecasting
    % Forecast densities
    y_hat_ARp      = mm + ss.*(X_fore(:,1:q)*beta_ARp + sqrt(sigma_ARp)*randn(1,ndraws));
    y_hat_KP       = mm + ss.*y_f_KP';
    y_hat_UCSV     = mm + ss.*(beta_UCSV(end,:) + sqrt(sigma_UCSV(end,:)).*randn(1,ndraws));      
    y_hat_TVPAR    = mm + ss.*(X_fore(:,1:q)*squeeze(beta_TVPAR(:,end,:))' + sqrt(sigma_TVPAR(:,end))'.*randn(1,ndraws));
    y_hat_FAC5     = mm + ss.*(X_fore2(:,1:(q+5))*beta_FAC5 + sqrt(sigma_FAC5).*randn(1,ndraws));
    y_hat_BAG      = mm + ss.*(X_fore2(:,1:q+5)*beta_BAG + sqrt(sigma_BAG)*randn(1,ndraws));
    y_hat_GPR      = mm + ss.*(ypred + ysd*randn(1,ndraws));
    y_hat_TVPDMA   = mm + ss.*(y_hat_TVPDMA(end,1) + sqrt(sigma_TVPDMA(end,:))*randn(1,ndraws));
    y_hat_TVPTVD   = mm + ss.*(y_hat_TVPTVD');
    y_hat_TVPTVS   = mm + ss.*(X_fore2(:,1:q+5)*squeeze(beta_TVPTVS(end,:,:)) + sqrt(sigma_TVPTVS(end,:)).*randn(1,200));    
    y_hat_VBKF1    = mm + ss.*(X_fore2(:,1:q+5)*beta_VBKF1(end,:)' + sqrt(sigma_VBKF1(end,:))*randn(1,ndraws));    
    y_hat_SSVS     = mm + ss.*(X_fore2*beta_SSVS + sqrt(sigma_SSVS)*randn(1,ndraws));
    y_hat_ELN      = mm + ss.*(X_fore2*beta_ELN + sqrt(sigma_ELN)*randn(1,ndraws));
    y_hat_VBKF2    = mm + ss.*(X_fore2*beta_VBKF2(end,:)' + sqrt(sigma_VBKF2(end,:))*randn(1,ndraws));
    y_hat_ELN2     = mm + ss.*(X_fore*beta_ELN2 + sqrt(sigma_ELN2)*randn(1,ndraws));
    y_hat_PLS      = mm + ss.*(X_fore*beta_PLS + sqrt(sigma_PLS)*randn(1,ndraws));
    y_hat_VBKF3    = mm + ss.*(X_fore*beta_VBKF3(end,:)' + sqrt(sigma_VBKF3(end,:))*randn(1,ndraws));

    
    % Predictive likelihoods
    PL_ARp         = ksdensity(y_hat_ARp,Yraw_fore);
    PL_KP          = ksdensity(y_hat_KP,Yraw_fore);
    PL_UCSV        = ksdensity(y_hat_UCSV,Yraw_fore);    
    PL_TVPAR       = ksdensity(y_hat_TVPAR,Yraw_fore);
    PL_FAC5        = ksdensity(y_hat_FAC5,Yraw_fore);
    PL_BAG         = ksdensity(y_hat_BAG,Yraw_fore);
    PL_GPR         = ksdensity(y_hat_GPR,Yraw_fore);
    PL_TVPDMA      = ksdensity(y_hat_TVPDMA,Yraw_fore);
    PL_TVPTVD      = ksdensity(y_hat_TVPTVD,Yraw_fore);
    PL_TVPTVS      = ksdensity(y_hat_TVPTVS,Yraw_fore);    
    PL_VBKF1       = ksdensity(y_hat_VBKF1,Yraw_fore);
    PL_SSVS        = ksdensity(y_hat_SSVS,Yraw_fore);
    PL_ELN         = ksdensity(y_hat_ELN,Yraw_fore);
    PL_VBKF2       = ksdensity(y_hat_VBKF2,Yraw_fore);
    PL_ELN2        = ksdensity(y_hat_ELN2,Yraw_fore);
    PL_PLS         = ksdensity(y_hat_PLS,Yraw_fore);
    PL_VBKF3       = ksdensity(y_hat_VBKF3,Yraw_fore);
    
    % Point forecasts (posterior medians)
    med_f_ARp      = median(y_hat_ARp',1);
    med_f_KP       = median(y_hat_KP',1);
    med_f_UCSV     = median(y_hat_UCSV',1);    
    med_f_TVPAR    = median(y_hat_TVPAR',1);
    med_f_FAC5     = median(y_hat_FAC5',1);
    med_f_BAG      = median(y_hat_BAG',1);
    med_f_GPR      = median(y_hat_GPR',1);
    med_f_TVPDMA   = median(y_hat_TVPDMA',1);
    med_f_TVPTVD   = median(y_hat_TVPTVD',1);
    med_f_TVPTVS   = median(y_hat_TVPTVS',1);     
    med_f_VBKF1    = median(y_hat_VBKF1',1);
    med_f_SSVS     = median(y_hat_SSVS',1);
    med_f_ELN      = median(y_hat_ELN',1);
    med_f_VBKF2    = median(y_hat_VBKF2',1);
    med_f_ELN2     = median(y_hat_ELN2',1);
    med_f_PLS      = median(y_hat_PLS',1);
    med_f_VBKF3    = median(y_hat_VBKF3',1);
             
    %% Calculate the statistics of interest
    MSFE(sample-T_thres+1,1)   = (med_f_ARp - Yraw_fore).^2;
    MSFE(sample-T_thres+1,2)   = (med_f_KP - Yraw_fore).^2;
    MSFE(sample-T_thres+1,3)   = (med_f_UCSV - Yraw_fore).^2;    
    MSFE(sample-T_thres+1,4)   = (med_f_TVPAR - Yraw_fore).^2;
    MSFE(sample-T_thres+1,5)   = (med_f_FAC5 - Yraw_fore).^2;
    MSFE(sample-T_thres+1,6)   = (med_f_BAG - Yraw_fore).^2;
    MSFE(sample-T_thres+1,7)   = (med_f_GPR - Yraw_fore).^2;
    MSFE(sample-T_thres+1,8)   = (med_f_TVPDMA - Yraw_fore).^2;
    MSFE(sample-T_thres+1,9)   = (med_f_TVPTVD - Yraw_fore).^2;
    MSFE(sample-T_thres+1,10)  = (med_f_TVPTVS - Yraw_fore).^2;    
    MSFE(sample-T_thres+1,11)  = (med_f_VBKF1 - Yraw_fore).^2;
    MSFE(sample-T_thres+1,12)  = (med_f_SSVS - Yraw_fore).^2;
    MSFE(sample-T_thres+1,13)  = (med_f_ELN - Yraw_fore).^2;
    MSFE(sample-T_thres+1,14)  = (med_f_VBKF2 - Yraw_fore).^2;
    MSFE(sample-T_thres+1,15)  = (med_f_ELN2 - Yraw_fore).^2;
    MSFE(sample-T_thres+1,16)  = (med_f_PLS - Yraw_fore).^2;
    MSFE(sample-T_thres+1,17)  = (med_f_VBKF3 - Yraw_fore).^2;
    
    MAFE(sample-T_thres+1,1)   = abs(med_f_ARp - Yraw_fore);
    MAFE(sample-T_thres+1,2)   = abs(med_f_KP - Yraw_fore);
    MAFE(sample-T_thres+1,3)   = abs(med_f_UCSV - Yraw_fore);    
    MAFE(sample-T_thres+1,4)   = abs(med_f_TVPAR - Yraw_fore);
    MAFE(sample-T_thres+1,5)   = abs(med_f_FAC5 - Yraw_fore);
    MAFE(sample-T_thres+1,6)   = abs(med_f_BAG - Yraw_fore);
    MAFE(sample-T_thres+1,7)   = abs(med_f_GPR - Yraw_fore);
    MAFE(sample-T_thres+1,8)   = abs(med_f_TVPDMA - Yraw_fore);
    MAFE(sample-T_thres+1,9)   = abs(med_f_TVPTVD - Yraw_fore);
    MAFE(sample-T_thres+1,10)  = abs(med_f_TVPTVS - Yraw_fore);    
    MAFE(sample-T_thres+1,11)  = abs(med_f_VBKF1 - Yraw_fore);
    MAFE(sample-T_thres+1,12)  = abs(med_f_SSVS - Yraw_fore);
    MAFE(sample-T_thres+1,13)  = abs(med_f_ELN - Yraw_fore);
    MAFE(sample-T_thres+1,14)  = abs(med_f_VBKF2 - Yraw_fore);
    MAFE(sample-T_thres+1,15)  = abs(med_f_ELN2 - Yraw_fore);
    MAFE(sample-T_thres+1,16)  = abs(med_f_PLS - Yraw_fore);
    MAFE(sample-T_thres+1,17)  = abs(med_f_VBKF3 - Yraw_fore);
    
    logPL(sample-T_thres+1,1)  = log(PL_ARp + 1e-16);
    logPL(sample-T_thres+1,2)  = log(PL_KP + 1e-16);
    logPL(sample-T_thres+1,3)  = log(PL_UCSV + 1e-16);    
    logPL(sample-T_thres+1,4)  = log(PL_TVPAR + 1e-16);
    logPL(sample-T_thres+1,5)  = log(PL_FAC5 + 1e-16);
    logPL(sample-T_thres+1,6)  = log(PL_BAG + 1e-16);
    logPL(sample-T_thres+1,7)  = log(PL_GPR + 1e-16);
    logPL(sample-T_thres+1,8)  = log(PL_TVPDMA + 1e-16);
    logPL(sample-T_thres+1,9)  = log(PL_TVPTVD + 1e-16);
    logPL(sample-T_thres+1,10) = log(PL_TVPTVS + 1e-16);    
    logPL(sample-T_thres+1,11) = log(PL_VBKF1 + 1e-16);
    logPL(sample-T_thres+1,12) = log(PL_SSVS + 1e-16);
    logPL(sample-T_thres+1,13) = log(PL_ELN + 1e-16);
    logPL(sample-T_thres+1,14) = log(PL_VBKF2 + 1e-16);
    logPL(sample-T_thres+1,15) = log(PL_ELN2 + 1e-16);
    logPL(sample-T_thres+1,16) = log(PL_PLS + 1e-16);
    logPL(sample-T_thres+1,17) = log(PL_VBKF3 + 1e-16);
end %recursive forecasts

clc;
disp('Nice it worked');
disp('   ')
disp('   ')

% Print Table of MSFEs, MAFEs, PLs
nlogPL=size(logPL,1);index=[];for i = 1:nlogPL; if any(logPL(i,:)<0); index = [index;i];end;end; logPL(index,:)=[];
disp(['Forecast horizon is ' num2str(nfore) ' quarters ahead'])
rMSFE = ([10000*mean(MSFE(:,1)) , mean(MSFE(:,2:end))./mean(MSFE(:,1))])'; 
rMAFE = ([100*mean(MAFE(:,1)) , mean(MAFE(:,2:end))./mean(MAFE(:,1))])';
rAPL  = ([mean(logPL(:,1)) , mean(logPL(:,2:end)) - mean(logPL(:,1))])';
model_names = {'AR','KP','UCSV','TVPAR','FAC5','BAG','GPR','DMA','TVD','VBKF1','SSVS','ELN','VBKF2','ELN2','PLS','VBKF3'};
T1 = table(rMSFE([1:9 11:end]),'RowNames',model_names);
disp(T1)


save(sprintf('%s_%s_%g_%s.mat',cell2mat(Ynames(index_variable)),'(_h_=',nfore,')'),'-mat');

