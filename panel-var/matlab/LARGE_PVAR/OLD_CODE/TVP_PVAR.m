% TVP_PVAR.m - Large TVP-PVAR analysis using forgetting factors
% SINGLE MODEL CASE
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
clc;

% Add path of data and functions
addpath('data');
addpath('functions');

%-------------------------------PRELIMINARIES--------------------------------------
lambda = 0.99;    % Forgetting factor for state error variance
kappa = 0.96;     % Decay factor for measurement error variance

% Please choose:
p = 1;    % Number of lags
N = 17;   % Number of cross sections
G = 2;    % Number of VAR variables for each cross-section
%----------------------------------------------------------------------------------

% Load data
% [Y,beta_true,sigma_true] = tvppvardgp(100,N,G,p);
Y = load('Y.dat');

SS1 = [1:G];
SS=[];
for i = 1:N
    GG = SS1+8*(i-1);
    SS = [SS, GG]; 
end
Y = Y(:,SS);

% Number of observations and dimension of X and Y
t = size(Y,1); % t is the time-series observations of Y
M = size(Y,2); % M is the dimensionality of Y
% ===================================| VAR EQUATION |==============================
% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Y,p);    % Y is [T x M]. ylag is [T x (Mp)]
ylag = ylag(p+1:t,:);
[x_t,K] = create_RHS(ylag,M,p,t);  % Form RHS matrix X_t = [1 y_t-1 y_t-2 ... y_t-k] for t=1:T
y_t = Y(p+1:t,:);     % Redefine VAR variables y
t=size(y_t,1);        % Time series observations
%----------------------------PRELIMINARIES---------------------------------
% SIGMA_t ~ IW(n_0, S_0)
n_0 = (M+2);
V_0 = .001*eye(M);
SIGMA_0 = 0.01*eye(M);%symmetric(V_0)./(n_0-M-1);

% OLS estimates
x1 = [ones(t,1) ylag(:,1:M)];
sam = t;
bb = inv(x1(1:sam,:)'*x1(1:sam,:))*(x1(1:sam,:)'*y_t(1:sam,:));
ss  = (y_t(1:sam,:)-x1(1:sam,:)*bb)'*(y_t(1:sam,:)-x1(1:sam,:)*bb)./(sam-p);

% loadings matrices for time-varying coefficients
% based on Canova and Ciccarelli (2013), page 22
nfac = N*G;
KSI_1 = zeros(K,N*G);
for i = 1:nfac
   KSI_1((i-1)*N*G+1:i*N*G,i)=1;   % Common factor for coefficients of eahc of the NG VAR eqs.
end
i_vec = zeros(N*G,N);
for i = 1:N
    i_vec((i-1)*G+1:i*G,i) = 1;
end
j_vec = zeros(N*G,G);
for j = 1:G
   j_vec(j:G:end,j) = 1; 
end
KSI_2 = zeros(K-N*G,N);
for i = 1:N
   KSI_2((i-1)*N*G*G+1:i*N*G*G,i) = repmat(i_vec(:,i),G,1); 
end
index_vec = zeros(N*G*G,G);
for j = 1:G
   index_vec((j-1)*N*G+1:j*N*G,j) = j_vec(:,j);
end
KSI_3 = zeros(K-N*G,G);
KSI_3 = repmat(index_vec,N,1);

KSI_2 = [zeros(N*G,N); KSI_2];     % Common factor for coefficients of each country (N)
KSI_3 = [zeros(N*G,G); KSI_3];     % Common factor for coefficients of each variable (G)

KSI_4 = [zeros(N*G,1) ; ones(K-N*G,1)];   % Common factor for ALL VAR coefficients, not intercepts
KSI_5 = zeros(K,N*G); KSI_5(1:N*G,1:N*G) = eye(N*G);   % Common factor for intercepts

KSI_ALL = [KSI_2, KSI_3, KSI_4, KSI_5];

% Initialize matrices
K_state = size(KSI_ALL,2);% nfac+N+G+2+N*G;
theta_pred = zeros(K_state,t);
theta_update = zeros(K_state,t);
R_t = zeros(K_state,K_state);
S_t = zeros(K_state,K_state);
A_t = zeros(K_state,K_state,t);

y_t_pred = zeros(t,M);
e_t = zeros(M,t);
V_t = zeros(M,M,t);
n_t = zeros(1,t);
SIGMA_t = zeros(M,M,t);

%----------------------------- END OF PRELIMINARIES ---------------------------

%======================= BEGIN KALMAN FILTER ESTIMATION =======================
tic;
for irep = 1:t   
    % Predict
    if irep==1
        theta_pred(:,irep) = zeros(K_state,1);
        R_t = 1*eye(K_state);
        sigma_Canova = 0.001;
    else
        theta_pred(:,irep) = theta_update(:,irep-1);
        R_t = S_t + diag(diag(((1-lambda)./lambda)*S_t));
    end
    
    xKSI = x_t((irep-1)*M+1:irep*M,:)*KSI_ALL;    
    y_t_pred(irep,:) = xKSI*theta_pred(:,irep);  % this is one step ahead prediction
    
    % Prediction error
    e_t(:,irep) = y_t(irep,:)' - y_t_pred(irep,:)';  % this is one step ahead prediction error   
        
    % first update SIGMA[t]
    e2_t = ((eye(N*G) + sigma_Canova*x_t((irep-1)*M+1:irep*M,:)*x_t((irep-1)*M+1:irep*M,:)'))\(e_t(:,irep)*e_t(:,irep)');
%     % WMD estimator
%     if irep == 1
%         n_t(irep) = n_0 + 1;  % Degrees of freedom
%         a_t = 1/n_t(irep);
%         V_t(:,:,irep) = (1-a_t)*V_0 + a_t*( (V_0^(0.5))*(SIGMA_0^(-.5))*e2_t*(SIGMA_0^(-.5))*(V_0^(0.5)) );                                    
%     else
%         n_t(irep) = kappa*n_t(irep-1) + 1;  % Degrees of freedom
%         a_t = 1/n_t(irep);
% %         V_t(:,:,irep) = kappa*V_t(:,:,irep-1) + e2_t/(xKSI*R_t*xKSI' + eye(M));
%         S1 = sqrtm(V_t(:,:,irep-1));
%         S2 = (SIGMA_t(:,:,irep-1)^(-.5));        
%         V_t(:,:,irep) = (1-a_t)*V_t(:,:,irep-1) + a_t*( S1*S2*e2_t*S2*S1 );
%     end
%     SIGMA_t(:,:,irep) = symmetric(V_t(:,:,irep))/(n_t(irep)-M-1);
       
    % EWMA estimator
    if irep==1
        SIGMA_t(:,:,irep) = kappa*SIGMA_0;
    else
        SIGMA_t(:,:,irep) = kappa*SIGMA_t(:,:,irep-1) + (1-kappa)*e2_t;
    end
    
    %update theta[t]  
    Rx = R_t*xKSI';
    KV = ((eye(N*G) + sigma_Canova*x_t((irep-1)*M+1:irep*M,:)*x_t((irep-1)*M+1:irep*M,:)'))*SIGMA_t(:,:,irep) + xKSI*Rx;
    KG = Rx/KV;
    theta_update(:,irep) = theta_pred(:,irep) + KG*e_t(:,irep); %#ok<*MINV>    
    S_t = R_t - KG*(xKSI*R_t);
end

% =====| KALMAN SMOOTHER BACKWARD RECURSIONS
% Rauch-Tung-Striebel fixed-interval smoother for the time-varying parameters
theta_new = 0*theta_update; theta_new(:,t) = theta_update(:,t);
SIGMA_t_new = 0*SIGMA_t; SIGMA_t_new(:,:,t) = SIGMA_t(:,:,t);
V_t_new = 0*V_t;    V_t_new(:,:,t) = V_t(:,:,t);
n_t_new = 0*n_t;    n_t_new(:,t) = n_t(:,t);  
for irep = t-1:-1:1
    theta_new(:,irep) = theta_update(:,irep) + lambda*(theta_new(:,irep+1) - theta_pred(:,irep+1)); 
    n_t_new(:,irep) = (1-kappa)*n_t(:,irep) + kappa*n_t_new(:,irep+1);
    V_t_new(:,:,irep) = (1-kappa)*V_t(:,:,irep) + kappa*V_t_new(:,:,irep+1);
    SIGMA_t_new(:,:,irep) = symmetric(V_t_new(:,:,irep))/(n_t_new(irep)-M-1);
end


% Forecasting
sims = 500;
theta_sim = zeros(K_state,sims);
alpha_sim = zeros(K,sims);
theta_sim = repmat(theta_update(:,end),1,sims);% + chol(R_t)'*randn(K_state,sims);
large_cov_chol = kron(sqrt(sigma_Canova)*eye((N*G + 1)),chol(SIGMA_t(:,:,end)));
alpha_sim = KSI_ALL*theta_sim + large_cov_chol'*randn(K,sims);
% for nsim = 1:sims
%     disp(nsim)
%     SIGMA_t_sim = iwishrnd(symmetric(V_t_new(:,:,end)),n_t_new(end));
%     large_cov_chol = kron(sqrt(sigma_Canova)*eye((N*G + 1)),chol(SIGMA_t_sim));
%     alpha_sim(:,nsim) = KSI_ALL*theta_sim(:,nsim) + large_cov_chol'*randn(K,1);
% end



toc;



