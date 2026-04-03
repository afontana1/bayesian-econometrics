% TVP_PVAR.m - Large TVP-PVAR analysis using forgetting factors
% This case adds DMA to select the optimal matrix XI (KSI)
%-------------------------------------------------------------------------------
% The model is:
%
%	 Y[t] = beta[t] x X[t] + E[t]
%    Beta[t] = KSI x Theta[t] + V[t]
%	 Theta[t] = Theta[t-1] + U[t]
%
% where X[t] = I x (Y[t-1],...,Y[t-p]) (Kronecker product), and E[t]~N(0,SIGMA[t]),
% V[t]~N(0,SIGMA[t] x sigma x I), and U[t]~N(0,W[t]).
%
%-------------------------------------------------------------------------------
% Notes: - 
%-------------------------------------------------------------------------------
% Written by Dimitris Korobilis and Gary Koop
% University of Glasgow and University of Strathclyde
% This version: 02 October, 2014
%-------------------------------------------------------------------------------

clear all;
close all;
clc; tic;

% Add path of data and functions
addpath('data');
addpath('functions');

%-------------------------------PRELIMINARIES--------------------------------------
lambda = 0.98;    % Forgetting factor for state error variance
kappa = 1;        % Decay factor for measurement error variance
alpha = 0.99;     % Forgetting factor for DMA

% Please choose:
p = 1;    % Number of lags
N = 17;   % Number of cross sections
G = 8;    % Number of macro variables (1st variable is exchange rates)

% Forecasting
nfore = 8;        % Forecast horizon (note: forecasts are iterated)
t0 = '1989Q4';    % Set last observation of initial estimation period 
nsim = 1000;      % Number of times to simulate from the predictive density
%----------------------------------------------------------------------------------
% ========| LOAD DATA
Y = load('Y.dat');
load yearlab.mat; yearlab = yearlab(p+1:end);
T = size(Y,1);

% ========| MODEL SELECTION SETTINGS
% Define grids of parameters to select with DMS
sigma = [0.1:0.1:1];
ngrid = length(sigma);
% Define number of models with different G's for DMA
nom = 2; % All models with G=2 to G=8, for all countries
KK = nom*ngrid;  % Total number of models used in DMA

% ========| DEFINE STORAGE MATRICES
f_l = zeros(T,KK);
omega_predict = (1/KK)*ones(T,KK);
omega_update = (1/KK)*ones(T,KK);
w_t = zeros(T,KK);

% ========| RECURSIVE FORECASTING
t0=find(strcmp(yearlab,t0)==1);  % Convert t0 to numeric value
for irep = t0:T-1         
    disp([num2str(100*((irep-t0)/(length(yearlab)-t0-1))) '% completed'])       
    toc;
    
    % Get sum of probabilities for all models (used in DMA)
    if irep > 1
        sum_prob_omega = sum((omega_update(irep-1,:)).^alpha);  % this is the sum of the nom model probabilities (all in the power of the forgetting factor 'eta')   
    end
    model_no = 0;
    
    % Define PVARs of different sizes (different macro fundamentals)
    for iom = 1:nom % Number of VAR variables for each cross-section
        % SS is a vector that selects only relevant G variables for each country
        G = iom+1;    % Number of macro fundamentals + the exchange rate                
        SS1 = [1:G];
        SS=[];    
        for i = 1:N
            GG = SS1+8*(i-1);
            SS = [SS, GG]; 
        end        
        % Generate dependent and independent variables for VAR, plus the \Xi's
        [y_t,x_t,M,K,t] = create_PVAR(Y(:,SS),p);
        [KSI_ALL,K_state] = create_KSI(N,G,K);       
        
        % Now loop over PVARs with different "sigma" parameters, conditional on a fixed size NG
        for igrid = 1:ngrid
            model_no = model_no + 1;
            sigma_Canova = sigma(igrid);
            % Estimate PVAR
            [theta_new,SIGMA_t_new,f_l] = PVARKFS(y_t,x_t,N,G,M,t,KSI_ALL,sigma_Canova,lambda,kappa);
            
            % DMA predict step
            if irep > 1
                omega_predict(irep,model_no) = (omega_update(irep-1,model_no).^alpha + 1e-30)./(sum_prob_omega + 1e-30);
            end            
            % Calculate weights w_t (used below for DMA update step)   
            w_t(irep,model_no) = omega_predict(irep,model_no)*f_l;
        end
    end
    % =======| DMA & DMS    
    % Convert DMA weights to DMA probabilities (DMA update step)   
    omega_update(irep,:) = (w_t(irep,:))./(sum(w_t(irep,:),2));   
    [value_DMS,i_DMS] = max(omega_update(irep,:));   % This is maximum probability at time t (DMS)
    
    % ======| FORECASTING
end




