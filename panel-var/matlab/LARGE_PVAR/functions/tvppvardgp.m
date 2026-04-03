function [y,beta_t,SIGMA] = tvppvardgp(T,N,G,L)
%--------------------------------------------------------------------------
%   PURPOSE:
%      Get matrix of Y generated from a TVP-PVAR model, with the structure
%      implied by Canova and Ciccarelli (2009)
%--------------------------------------------------------------------------
%   INPUTS:
%     T     - Number of observations (rows of Y)
%     N     - Number of countries
%     G     - Number of series for each country
%     L     - Number of lags
%
%   OUTPUT:
%     y     - [T x N] matrix generated from VAR(L) model
% -------------------------------------------------------------------------

randn('seed',sum(100*clock));
rand('seed',sum(100*clock));
%-----------------------PRELIMINARIES--------------------   
NG = N*G;
K = N*G*N*G*L;

% loadings matrices for time-varying coefficients
% based on Canova and Ciccarelli (2013), page 22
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
% KSI_3 = zeros(K-N*G,G);
KSI_3 = repmat(index_vec,N,1);
KSI_4 = ones(K,1);

KSI_ALL =  [KSI_4, KSI_2, KSI_3];
K_state = size(KSI_ALL,2);

% Generate PVAR covariance matrix SIGMA
PSI = eye(NG); for i=1:NG;for j=i+1:NG; PSI(i,j)=0.5;end;end
SIGMA = inv(PSI*PSI');

% Generate lower dimensional factors theta_t
theta_t = zeros(T,K_state);
theta_t(1,:) = (0.1*rand(1,K_state)-0.05) + (T^-2)*randn(1,K_state);
for i=2:T
    theta_t(i,:) = theta_t(i-1,:) + (T^-2)*randn(1,K_state);
end

% Generate PVAR coefficients beta_t
sigma_sq = 0.0001;
beta_t = zeros(T,K);
for i=1:T
   beta_t(i,:) = theta_t(i,:)*KSI_ALL' + randn(1,K)*chol(kron(sigma_sq*eye(NG*L),SIGMA));
end

%----------------------GENERATE--------------------------
y = zeros(T,NG);
B = reshape(beta_t(1,:), NG,NG*L);
y(1,:) = rand(1,NG)*B + randn(1,NG)*chol(SIGMA);
for i = 2:T
    B = reshape(beta_t(i,:), NG,NG*L);
    y(i,:) = y(i-1,:)*B + randn(1,NG)*chol(SIGMA);
end
