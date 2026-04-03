% Kuo and Mallick VAR variable-covariance selection for VARs
% This code replicates the results in Korobilis (2013) VAR forecasting
% using Bayesian Variable Selection, Journal of Applied Econometrics.
% ---------------------
% April 2014: I have updated the code in order to remove some
% inefficiencies and make it faster

clear all; close all;
clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

% Add path of random number generators
addpath('functions')

% Load Korobilis (2008) quarterly data
load ydata.dat;

Yraw = ydata;
%--------------------------DATA HANDLING-----------------------------------
[Traw m] = size(Yraw);

plag=4; %choose number of lags
nfore = 4; %forecasts ahead


% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Yraw,plag);

n = (1+plag*m)*m; % total number of regression coefficients
nm = n-m; % number of restricted regression coefficients
p = (1+plag*m);
x1 = [ones(Traw-plag,1) ylag(plag+1:Traw,:)];

ind_restr = zeros(m,1);
% index which columns of x are not under restrictions
for ii=1:m
    ind_restr(ii,1)=(ii-1)*p+1;
end

% Form y matrix accordingly
% Delete first "L" rows to match the dimensions of X matrix
Yraw = Yraw(plag+1:Traw,:); % This is the final Y matrix used for the VAR
y1 = Yraw;
%Traw was the dimesnion of initial data. T is the number of actual 
%time series observations of ymat and xmat (final Y & X)
T=Traw-plag;
% ----------------Gibbs related preliminaries
nsave = 30000;   % Number of draws to save
nburn = 20000;  % Number of draws to discard
ntot = nsave + nburn;  % Number of total draws

T_thres = 72;
T_full = T;
anumber = T_full-T_thres+1;
MSFE_full = zeros(anumber,m,nfore);
MAFE_full = zeros(anumber,m,nfore);
BIAS_full = zeros(anumber,m,nfore);
PL_full = zeros(anumber,nfore);
DM_full = zeros(anumber,nsave,m,nfore);
for sample = T_thres:T_full
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )

    if sample <= T_full-nfore
        Yraw_f = Yraw(sample+1:sample+nfore,:); %Out-of-sample observations
    else
        Yraw_f = [Yraw(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),m)];
    end
    
    y2 = y1(1:sample,:);
    y = y2(:);
    x2 = x1(1:sample,:);
    x = kron(eye(m),x2);
    T=sample;
    
    beta_draws = zeros(nsave,n);
    beta_draws_nor = zeros(nsave,n);
    gamma_draws = zeros(nsave,n);
    sigma_draws = zeros(nsave,m,m);
    sigma_draws_nor = zeros(nsave,m,m);
    y_foredraws = zeros(nsave,nfore,m);
    PL_draws = zeros(nsave,nfore);
    % ----------------Set priors
    % beta_VS ~ N(b0_VS,D0_VS)
    b0 = 0*ones(n,1);
    D0 = 9*eye(n);
    for ii = 1:m
        D0((ii-1)*p+1,(ii-1)*p+1) = 100;
    end
    D0_inv = inv(D0);
    % gamma_j ~ Bernoulli(1,p_j), for j = 1,...,p
    p_j = 0.5*ones(n,1);
    
    % sigma ~ iWishart(a,eta)
    a = 0;
    eta = 1*eye(m);
    eta_inv = 0*inv(eta);
    
    % Initialize parameters
    gamma = ones(n,1);
    beta_OLS = inv(x'*x)*(x'*y);
    beta_OLS2 = inv(x2'*x2)*(x2'*y2);
    sse = (y2 - x2*beta_OLS2)'*(y2 - x2*beta_OLS2);
    sigma = sse./(T-(p-1));
    sigma_inv = inv(sigma);
    V = kron(sigma_inv,eye(T));
    index_kron = find(V~=0);

    tic;
    for irep = 1:ntot
        if mod(irep,500)==0
            disp(irep)
            toc;  
        end
        
        % Create the VAR covariance matrix in the SURE model, and the restricted
        % data matrix x*GAMMA
        % NOTE: The code below is a faster way of calculating the kronecker
        % product at each iternation, especially when T grows large...
        Vtemp = zeros(T*m*m,1);
        for i = 1:m       
            Vtemp((i-1)*m*T+1:i*m*T) = repmat(sigma_inv(:,i),T,1);
        end
        V(index_kron)=Vtemp;
%         V=kron(sigma_inv,eye(T));        
        
        % STEP 1: update BETA
        x_star = (ones(T*m,1)*gamma').*x;
        beta_var = inv(D0_inv + x_star'*V*x_star);
        beta_mean = beta_var*(D0_inv*b0 + x_star'*V*y);
        beta = beta_mean + chol(beta_var)'*randn(n,1);
        beta_mat = reshape(beta,p,m);        
        
        % STEP 2: update GAMMA
        % It is preferable to draw each gamma(j) in random order
        ind_perm = randperm(n)';        
        for kk = 1:n
            j = ind_perm(kk);
            % Don't restrict intercepts
            if sum(find(ind_restr==j))>0
            % Restrict only autoregressive coefficients
            else
                theta = beta.*gamma;
                theta_j_star = theta;
                theta_j_star_star = theta;       
                theta_j_star(j) = beta(j);
                theta_j_star_star(j) = 0;                
%                 c_j = p_j(j)*exp(trace(-0.5*(y2 - x2*reshape(theta_j_star,p,m))*sigma_inv*(y2 - x2*reshape(theta_j_star,p,m))'));
%                 d_j = (1-p_j(j))*exp(trace(-0.5*(y2 - x2*reshape(theta_j_star_star,p,m))*sigma_inv*(y2 - x2*reshape(theta_j_star_star,p,m))'));
                c_j = p_j(j)*exp(-0.5*(y - x*theta_j_star)'*V*(y - x*theta_j_star));       
                d_j = (1-p_j(j))*exp(-0.5*(y - x*theta_j_star_star)'*V*(y - x*theta_j_star_star));
                p_j_tilde = c_j / (c_j+d_j);       
                gamma(j) = bernoullirnd(p_j_tilde);
            end
        end
        
        % STEP 3: update SIGMA
        gamma_mat = reshape(gamma,p,m);
        theta = beta_mat.*gamma_mat;        
        R_1 = inv(eta_inv + (y2 - x2*theta)'*(y2 - x2*theta));
        R_2 = (a + T);
        sigma_inv = wish(R_1,R_2);
        sigma=inv(sigma_inv);
    
        % Save draws of the posterior
        if irep > nburn
            beta_draws(irep-nburn,:) = beta;
            gamma_draws(irep-nburn,:) = gamma;
            sigma_draws(irep-nburn,:,:) = sigma;
    
            % Now do h-step ahead forecasting
            X_FORE = [y2(T,:) x2(T,2:m*(plag-1)+1)];
            beta_fore = theta';
            miu = [beta_fore(:,1) ; zeros(m*(plag-1),1)];
            BETA_FORE = [beta_fore(:,2:end); eye(m*(plag-1)) zeros(m*(plag-1),m)];    
            y_fore = zeros(nfore,m);
            VAR_MEAN = 0;
            for ii = 1:nfore              
                VAR_MEAN =  VAR_MEAN + (BETA_FORE^(ii-1))*miu;   
                FORECASTS = VAR_MEAN + (BETA_FORE^ii)*X_FORE';          
                y_fore(ii,:) = FORECASTS(1:m,:)';   
                PL_draws(irep-nburn,ii) = mvnpdf(Yraw_f(ii,:),y_fore(ii,:),sigma);
            end
            y_foredraws(irep-nburn,:,:) = y_fore;
        end
    end
    
   % Get posterior predictive median
   med_forecast = squeeze(median(y_foredraws,1));
   % Now calculate the statistics of interest
   for i_I = 1:nfore
       DM_full(sample-T_thres+1,:,:,i_I) = (squeeze(y_foredraws(:,i_I,:)) - repmat(Yraw_f(i_I,:),nsave,1)).^2;   
       BIAS_full(sample-T_thres+1,:,i_I) = (med_forecast(i_I,:) - Yraw_f(i_I,:));
       MSFE_full(sample-T_thres+1,:,i_I) = (med_forecast(i_I,:) - Yraw_f(i_I,:)).^2;
       MAFE_full(sample-T_thres+1,:,i_I) = abs(med_forecast(i_I,:) - Yraw_f(i_I,:));
       PL_full(sample-T_thres+1,i_I)   =  mean(PL_draws(:,i_I));
   end   
end

% Change this to you
% cd D:\MATLAB_CODE\VAR_variable_selection\Results;
model='KM_VAR_R';
save(sprintf('%s_%g_%g.mat',model,plag,nfore),'-mat');
% cd D:\MATLAB_CODE\VAR_variable_selection;


toc;