% QR-BMA.m: Code that does Bayesian Model Averaging in the quantile regression model
%--------------------------------------------------------------------------
% Written by Dimitris Korobilis
% University of Glasgow
% April 2015
%--------------------------------------------------------------------------

clear all;
close all;
clc;

addpath('data')
addpath('functions')

%---------------------------| USER INPUT |---------------------------------
% Gibbs-related preliminaries
nsave = 2000;           % Number of draws to save
nburn = 2000;           % Number of draws to discard
ntot = nsave + nburn;   % Number of total draws
iter = 500;             % Print every "iter" iteration

lags = 2;               % Lags of the dependent variable (CPI)

% Forecast preliminaries
nfore = 1;                 % Forecast horizon
%--------------------------------------------------------------------------

tic;
% ==============| Load data
load data.mat;

% Transform to stationarity
all_series = [];
for i = 1:size(data,1)
    tcode = data{i,3};
    if tcode == 5    % Annualized growth rates
        all_series(:,i) = 400*transx(data{i,1}(:,end),tcode);
    elseif tcode == 4 || tcode == 2 % Logs or differences
        all_series(:,i) = 4*transx(data{i,1}(:,end),tcode);
    else             % Levels
        all_series(:,i) = data{i,1}(:,end);
    end
end

% Specify which series are LHS and which are RHS
Yraw_full = yfcsta(all_series(:,1),data{1,3}(1),nfore);
Yraw_full_lags = all_series(:,1);
Zraw = all_series(:,2:end);

% Now correct observations after taking lagged values
Yraw_full = Yraw_full(1:end-nfore,:);
Yraw_full_lags = Yraw_full_lags(1:end-nfore,:);
Zraw = Zraw(1:end-nfore,:);

% Create RHS variables, x
ylag = mlag2(Yraw_full_lags,lags-1);  % This routine creates the lagged dep variables   
if lags>0
    Xraw = [ones(size(ylag(lags:end,:),1),1) Yraw_full_lags(lags:end,:) ylag(lags:end,:) Zraw(lags:end,:)];
    Yraw = Yraw_full(lags:end,:);
elseif lags==0
    Xraw = [ones(size(ylag(1:end,:),1),1) Zraw(1:end,:)];
    Yraw = Yraw_full(1:end,:);
end

y = Yraw;
x = Xraw;
[T,p] = size(x);

% ==============| Get OLS coefficients
beta_OLS = (y'/x')';
sigma_OLS = (y-x*beta_OLS)'*(y-x*beta_OLS)./(T-p-1);

% ==============| Define priors
% prior for beta ~ N(0,V)
V = 9*eye(p);
Vinv = inv(V);

% prior for sigma2 ~ IG(a0,b0)
a0 = 0.1;
b0 = 0.1;

% ==============| Initialize vectors
quant = [5:5:95]./100;
n_q = length(quant);

beta = zeros(p,n_q);
z = ones(T,n_q);
sigma2 = zeros(1,n_q);
theta = zeros(1,n_q);  
tau_sq = zeros(1,n_q);

% ==============| Storage matrices
beta_draws = zeros(p,n_q,nsave);

for irep = 1:ntot
    % Print every "iter" iterations on the screen
    if mod(irep,iter)==0
        disp(irep)
        toc;
    end
    for q = 1:n_q   % sample for each quantile
        tau_sq(:,q) = 2/(quant(q)*(1-quant(q)));
        theta(:,q) = (1-2*quant(q))/(quant(q)*(1-quant(q)));   
        
        % Sample regression variance sigma2
        a1 = a0 + 3*T/2;
        sse = (y-x*beta(:,q) - theta(:,q)*z(:,q)).^2;
        a2 = b0 + sum(sse./(2*z(:,q)*tau_sq(:,q))) + sum(z(:,q));       
        sigma2(1,q) = 1./gamrnd(a1,1./a2);
        
        % Sample regression coefficients beta      
        U = diag( 1./(sqrt(sigma2(1,q)).*tau_sq(:,q).*z(:,q)) );
        y_tilde = y - theta(:,q)*z(:,q);
        xsq = (x'*U);
        V_beta = inv(xsq*x + Vinv);
        miu_beta = V_beta*(xsq*y_tilde);    
        beta(:,q) = miu_beta + chol(V_beta)'*randn(p,1);
    
        % Sample latent variables z_{t}
        for t = 1:T            
            k1 = sqrt(theta(:,q).^2 + 2*tau_sq(:,q))/abs(y(t,:)-x(t,:)*beta(:,q));
            k2 = (theta(:,q).^2 + 2*tau_sq(:,q))/tau_sq(:,q);
            z(t,q) = max(1./Draw_IG(k1,k2),1e-4);                       
        end
    end
    
    if irep > nburn
       beta_draws(:,:,irep-nburn) = beta;
    end
end
