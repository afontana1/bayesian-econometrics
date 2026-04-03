% TVP_AR_SW: Unobserved components model with stochastic volatility
% --------------------------------------------------------------------------
% This code implements the model in Stock and Watson (2007).
% ***********************************************************
% The model for inflation (y(t)) is:
%     
%         y(t)  = m(t) +  u(t)
%         m(t) = m(t-1) + e(t)
%
%  where u(t)~N(0,h(t)), e(t)~N(0,w(t)) with stochastic volatilities:
%
%         log(h(t)) = log(h(t-1)) + eta1(t)
%         log(w(t)) = log(w(t-1)) + eta2(t)
%
%  where eta1(t)~N(0,Q) and eta2~N(0,W).
% *************************************************************************
%   VERSION: 
%      This version: June 18, 2009
%   COMPATIBILITY: 
%      Written in MATLAB 2008b 64-bit for Windows
%   AUTHOR: 
%      Dimitris Korobilis
%      Department of Economics, University of Strathclyde
%      dikorombilis@yahoo.gr
%
%   Enjoy! (...and extend/modify)
% --------------------------------------------------------------------------
clear all;
clc;
tic;
RandStream.setDefaultStream(RandStream('mt19937ar','seed',sum(100*clock)));

for var_rep = 1:2

%===========================| USER INPUT |=================================
% Gibbs related preliminaries
nrep = 1500;           % Gibbs draws to keep
nburn = 800;          % Burn in phase
ntot = nrep + nburn;   % Total draws
it_print = 100;        % Print every "it_print"-th iteration

% Model specification
lags = 1;             % Number of AR lags

forecasting = 1;      % 0: no forecasting; 1: forecasting
forecast_method = 1;  % 0: Iterated forecasts; 1: Direct forecasts
nfore = 12;            % Number of predictions steps ahead 
nforerep = 2;         % Nubmer of times to forecast at each MCMC iteration

% Define the last observation of the first sample used to start producing forecasts
% recursively
first_sample_ends = cellstr('1990.Q4');

% ===========================| LOAD DATA |=================================
% Load the US macro series
load UKdata.mat;
load yearlab.mat;
load namesY.mat;
data=UKdata;
%---------------
if var_rep == 1 
    index_variable = 68;
elseif var_rep == 2
    index_variable = 116;
end
    
% Transform the series
if forecast_method == 0
    Yraw_full = data;
    Yraw_4_lags = data;
elseif forecast_method == 1    
    Yraw_full = yfcsta(data(:,index_variable),5,nfore);
    Yraw_full = Yraw_full(1:end-nfore);
    Yraw_4_lags = data(:,index_variable);
    nn_fore = nfore;
    nfore = 1;
end

% Get of observations for first period to do forecasting
T_full = size(Yraw_full,1);
date = cellstr('1995.M12');
T_thres = find(strcmp(yearlab,date)==1);

anumber = T_full-T_thres;
MSFE_full = zeros(anumber,nfore);
MAFE_full = zeros(anumber,nfore);
PL_full   = zeros(anumber,nfore);
M_used    = zeros(anumber,1);

for sample = T_thres:T_full
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )
    clear y X P V betas sigma2
    
Yraw = Yraw_full(1:sample,:);%In-sample observations
if sample <= T_full-nfore
    Yraw_f = Yraw_full(sample+1:sample+nfore,:); %Out-of-sample observations
else
    Yraw_f = [Yraw_full(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),1)];
end
%===========================| PRELIMINARIES |==============================
% Get time series observations
traw = size(Yraw,1);

% Create RHS variables, x
if forecast_method == 0
    ylag = mlag2(Yraw_4_lags,lags);  % This routine creates the lagged dep variables   
    Z = [ones(traw-lags,1) ylag(lags+1:traw,:)];   
    m = lags + 1;
elseif forecast_method == 1       
    if lags>0
        ylag = Yraw_4_lags;
        if lags>1   
            ylag = [ylag mlag2(Yraw_4_lags,lags-1)];   
        end
    else
        ylag = [];
    end
    Z = [ones(traw-lags,1) ylag(lags+1:traw,:)];
    m = lags + 1;
end

% Correct # of observations of y after taking lags
y = Yraw(lags+1:end,:)';
t = size(y,2);
% Get OLS quantities
beta_hat = y/Z';
sigma_hat = (y'-Z*beta_hat')'*(y'-Z*beta_hat')./(t-m-1);

%========= PRIORS:
% Use uninformative values
B_OLS = beta_hat'./5;%zeros(m,1);
VB_OLS = sigma_hat*inv(Z'*Z);
sigma_OLS = sigma_hat./4;

% Set some hyperparameters here (see page 831, end of section 4.1)
k_Q = 0.01;
k_W = 0.01;

%-------- Now set prior means and variances (_prmean / _prvar)
% B_0 ~ N(B_OLS, 4Var(B_OLS))
B_0_prmean = B_OLS;
B_0_prvar = 4*VB_OLS;
% log(sigma_0) ~ N(log(sigma_OLS),I_n)
sigma_prmean = sigma_OLS;
sigma_prvar = 1;

% Note that for IW distribution I keep the _prmean/_prvar notation,
% but these are scale and shape parameters...
% Q ~ IW(k2_Q*size(subsample)*Var(B_OLS),size(subsample))
Q_prmean = ((k_Q).^2)*(1+m)*VB_OLS;
Q_prvar = 1 + m;
% W ~ IW(k2_W*(1+dimension(W))*I_n,(1+dimension(W)))
W_prmean = ((k_W)^2)*2;
W_prvar = 2;

% Parameters of the 7 component mixture approximation to a log(chi^2)
% density:
q_s = [0.00730; 0.10556; 0.00002; 0.04395; 0.34001; 0.24566; 0.25750];
m_s = [-10.12999; -3.97281; -8.56686; 2.77786; 0.61942; 1.79518; -1.08819];
u2_s = [5.79596; 2.61369; 5.17950; 0.16735; 0.64009; 0.34023; 1.26261];

%========= INITIALIZE MATRICES:
% Specify covariance matrices for measurement and state equations
consQ = 0.01;
consW = 0.01;
Wdraw = consW;
Qdraw = consQ*eye(m);
Btdraw = zeros(m,t);
Sigtdraw = 0.1*ones(1,t);
sigtS = ones(t,1);
statedrawS = 5*ones(t,1);
Zs = ones(t,1);
prwS = zeros(numel(q_s),1);

% Storage matrices for posteriors and stuff
Bt_draws = zeros(m,t,nrep);
Sigt_draws = zeros(t,nrep);
Q_draws = zeros(m,m,nrep);
W_draws = zeros(1,nrep);
%----------------------------- END OF PRELIMINARIES ---------------------------

%====================================== START SAMPLING ========================================
%==============================================================================================
tic; % This is just a timer
disp('Number of iterations');

for irep = 1:nrep + nburn    % GIBBS iterations starts here
    % Print iterations
    if mod(irep,it_print) == 0
        disp(irep);toc;
    end
    
    % Sample trend inflation (Bt) using Carter and Kohn (1994)
    [Btdraw,log_lik] = carter_kohn(y,Z,sigtS,Qdraw,m,1,t,B_0_prmean,B_0_prvar);
    
    Btemp = Btdraw(:,2:t)' - Btdraw(:,1:t-1)';
    sse_2 = zeros(m,m);
    for i = 1:t-1
        sse_2 = sse_2 + Btemp(i,:)'*Btemp(i,:);
    end
    
    % Qdraw is the variance of the state equation stochastic volatility
    Qinv = inv(sse_2 + Q_prmean);
    Qinvdraw = wish(Qinv,t+Q_prvar);
    Qdraw = inv(Qinvdraw);
   
    % Sample Sigma elements from Normal distribution
    y2 = [];
    for i = 1:t
        ytemps = y(:,i) - Z(i,:)*Btdraw(:,i);
        y2 = [y2  (ytemps.^2)]; %#ok<AGROW>
    end   
    yss = log(y2' + 0.000001);

    %First draw volatilities conditional on sdraw
    vart = zeros(t,1);
    yss1 = zeros(t,1);
    for i = 1:t           
        imix = statedrawS(i,1);
        vart(i,1) = u2_s(imix);
        yss1(i,1) = yss(i,1) - m_s(imix) + 1.2704;
    end
    
    % Draw the measurement error volatility using CK
    [Sigtdraw,log_lik3] = carter_kohn(yss1',2*Zs,vart,Wdraw,1,1,t,sigma_prmean,sigma_prvar);
    
    % Next draw statedraw (chi square approximation mixture component)
    % conditional on Sigtdraw       
    for i = 1:t
        for j = 1:numel(m_s)
            temp1= (1/sqrt(2*pi*u2_s(j)))*exp(-.5*(((yss(i,1) - 2*Sigtdraw(1,i) - m_s(j) + 1.2704)^2)/u2_s(j)));
            prwS(j,1) = q_s(j,1)*temp1;
        end
        prwS = prwS./sum(prwS);
        cprwS = cumsum(prwS);
        trand = rand(1,1);
        if trand < cprwS(1,1); imix=1;
        elseif trand < cprwS(2,1), imixS=2;
        elseif trand < cprwS(3,1), imixS=3;
        elseif trand < cprwS(4,1), imixS=4;
        elseif trand < cprwS(5,1), imixS=5;
        elseif trand < cprwS(6,1), imixS=6;
        else imixS=7; 
        end
        statedrawS(i,1)=imixS;
    end
        
    sigtS = exp(Sigtdraw');

    Sigttemp = Sigtdraw(:,2:t)' - Sigtdraw(:,1:t-1)';

    sse_2 = 0;
    for i = 1:t-1
        sse_2 = sse_2 + Sigttemp(i,:)'*Sigttemp(i,:);
    end
    
    % Draw the variance of the meaasurement error stochastic volatility
    Winv = inv(sse_2 + W_prmean);
    Winvdraw = wish(Winv,t+W_prvar);
    Wdraw = inv(Winvdraw);%0.2;
    
    %----------------------------SAVE AFTER-BURN-IN DRAWS AND IMPULSE RESPONSES -----------------
    if irep > nburn;
        Bt_draws(:,:,irep-nburn) = Btdraw;
        Sigt_draws(:,irep-nburn) = Sigtdraw';
        Q_draws(:,:,irep-nburn) = Qdraw;
        W_draws(:,irep-nburn) = Wdraw;
        %==========Forecasting
        if forecasting == 1
            y_fore = zeros(nforerep,nfore);
            PL = zeros(nforerep,nfore);
            for forep = 1:nforerep
                betas_fore = [Btdraw(:,t)' ; zeros(nfore,m)];
                sigma2_fore = [sigtS(t); zeros(nfore,1)];
                for ii = 1:nfore                    
                    % Update the parameters
                        betas_fore(ii+1,:) = betas_fore(ii,:) + randn(1,m)*chol(Qdraw);
                        % We do not want to forecast with explosive
                        % parameter draws. Here I check only the AR(1)
                        % coefficient and if it is explosive I set it back
                        % to the previous regime (instead of drawing again
                        % until stationary which can be inefficient computationally)
                       if abs(betas_fore(ii+1,1 + 1)) >= 1.000                        
                          betas_fore(ii+1,1 + 1) = betas_fore(ii,1 + 1);
                       end
                        log_sigma_tplusone = log(sigma2_fore(ii,:)) + sqrt(Wdraw)*randn;
                        sigma2_fore(ii+1,:) = exp(log_sigma_tplusone);
                end
                X_fore = [1 y(:,t) Z(t,2:lags)];
                y_hat = X_fore*betas_fore(2,:)' + sqrt(sigma2_fore(2))*randn;
                y_fore(forep,1) = y_hat;
                for ii = 1:nfore-1  % Predict T+2, T+3 until T+h                             
                    if ii < lags 
                        X_fore = [1 y_hat X_fore(:,2:lags)];                       
                        % This gives the forecast T+i for i=1,..,p                             
                        y_hat = X_fore*betas_fore(ii+2,:)' + sqrt(sigma2_fore(ii+2))*randn;     
                        y_fore(forep,ii+1) = y_hat;
                    elseif  ii >= lags
                        X_fore = [];  
                        for indlag = 1:lags                  
                            X_fore =  [X_fore y_fore(forep,ii - indlag + 1)];       %#ok<AGROW>
                        end
                        X_fore = [1 X_fore]; %#ok<AGROW>
                        y_hat = X_fore*betas_fore(ii+2,:)' + sqrt(sigma2_fore(ii+2))*randn;
                        y_fore(forep,ii+1) = y_hat;
                    end
                end %  the last value of 'Y_temp' is the prediction T+h
                %PL(forep,:) = ksdensity(y_fore(forep,:),Yraw_f');                         
            end  % End forecasting nforerep times
            y_foredraws(((irep-nburn)-1)*nforerep+1:(irep-nburn)*nforerep,:) = y_fore;
            %PLdraws(((irep-nburn)-1)*nforerep+1:(irep-nburn)*nforerep,:) = PL;
        end  % End forecasting        
    end  % End saving after burn-in draws
end %END main Gibbs loop (for irep = 1:nrep+nburn)
clc;
toc; % Stop timer and print total time
%=============================GIBBS SAMPLER ENDS HERE==================================
% qus = [.16, .5, .84];
% Bt_quant = squeeze(quantile(Bt_draws,qus,3));
% Sigt_quant = squeeze(quantile(Sigt_draws,qus,2));
% Q_mean = mean(Q_draws,3);
% W_mean = mean(W_draws,2);


if forecasting == 1
% Get posterior predictive median
med_forecast = median(y_foredraws,1);
% Now calculate the statistics of interest
MSFE_full(sample-T_thres+1,:) = (med_forecast - Yraw_f').^2;
MAFE_full(sample-T_thres+1,:) = abs(med_forecast - Yraw_f');
%PL_full(sample-T_thres+1,:)   = mean(PLdraws,1);
for i_I = 1:nfore
    PL_full(sample-T_thres+1,i_I)   =  ksdensity(y_foredraws(:,i_I),Yraw_f(i_I));
end
end

end %recursive forecasts
cd D:\MATLAB_CODE\FactorDMA\tvp_ar\Results;
model='TVP_AR';
save(sprintf('%s_%s_%g_%g.mat',model,cell2mat(namesY(var_rep)),lags,nn_fore),'-mat');
pause(3);
cd D:\MATLAB_CODE\FactorDMA\tvp_ar;
end