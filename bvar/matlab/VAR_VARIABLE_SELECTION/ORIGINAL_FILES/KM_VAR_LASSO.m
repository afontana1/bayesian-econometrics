% Kuo and Mallick VAR variable-covariance selection

clear all;
clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

% Add path of random number generators
addpath('functions')

% Load Korobilis (2008) quarterly data
load ydata.dat;

Y = ydata;
%load Y.mat;
y=Y;
%--------------------------DATA HANDLING-----------------------------------
[Traw m] = size(y);

plag=4; %choose number of lags
nfore = 8; %forecasts ahead

% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(y,plag);

n = (1+plag*m)*m; % total number of regression coefficients
nm = n-m; % number of restricted regression coefficients
p = (1+plag*m);
x2 = [ones(Traw-plag,1) ylag(plag+1:Traw,:)];
x = kron(eye(m),x2);

ind_restr = zeros(m,1);
% index which columns of x are not under restrictions
for ii=1:m
    ind_restr(ii,1)=(ii-1)*p+1;
end

% Form y matrix accordingly
% Delete first "L" rows to match the dimensions of X matrix
y2 = y(plag+1:Traw,:); % This is the final Y matrix used for the VAR
y = y2(:);
%Traw was the dimesnion of initial data. T is the number of actual 
%time series observations of ymat and xmat (final Y & X)
T=Traw-plag;
% ----------------Gibbs related preliminaries
nsave = 1;   % Number of draws to save
nburn = 0;  % Number of draws to discard
ntot = nsave + nburn;  % Number of total draws

beta_draws = zeros(nsave,n);
beta_draws_nor = zeros(nsave,n);
gamma_draws = zeros(nsave,n);
sigma_draws = zeros(nsave,m,m);
tau2_draws = zeros(nsave,n);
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
rd = inv(sigma);

tic;
for irep = 1:ntot
    if mod(irep,500)==0
        disp(irep)
        toc;
    end
    V=kron(rd,eye(T));
    x_star = (ones(T*m,1)*gamma').*x;
    % update beta
    beta_var = inv(inv(D0) + x_star'*V*x_star);
    beta_mean = beta_var*(x_star'*V*y);
    beta = beta_mean + chol(beta_var)'*randn(n,1);
    
    % 2. Update tau2_j from Inverse Gamma
    for j = 1:n
        a1 = 0.5;
        a2 = 0.5*(beta(j,1).^2);
        tau2_inverse = Draw_Gamma(a1,a2);
        tau2(j,1) = 1/tau2_inverse + 1e-8;
    end
    
    tau2(tau2>=100000) = 100000;
    D0 = diag(tau2);
    for ii = 1:m
        D0((ii-1)*p+1,(ii-1)*p+1) = 100;
    end
    
    beta_mat = zeros(p,m);
    for i=1:m
        beta_mat(:,i) = beta((i-1)*p+1:i*p,:);
    end
    
    % It is preferable to draw each gamma(j) in random order
    ind_perm = randperm(n)';
    % update gamma
    for kk = 1:n
        j = ind_perm(kk);
        if sum(find(ind_restr==j))>0
        else
        theta = beta.*gamma;
        theta_j_star = theta;
        theta_j_star_star = theta;
        theta_j_star(j) = beta(j);
        theta_j_star_star(j) = 0;
        c_j = p_j(j)*exp(-0.5*(y - x*theta_j_star)'*V*(y - x*theta_j_star));
        d_j = (1-p_j(j))*exp(-0.5*(y - x*theta_j_star_star)'*V*(y - x*theta_j_star_star));
        p_j_tilde = c_j / (c_j+d_j);
        gamma(j) = bernoullirnd(p_j_tilde);
        end
    end
        
    gamma_mat = zeros(p,m);
    for i=1:m
        gamma_mat(:,i) = gamma((i-1)*p+1:i*p,:);
    end
        
    theta = beta_mat.*gamma_mat;
    % update sigma
    R_1 = inv(eta_inv + (y2 - x2*theta)'*(y2 - x2*theta));
    R_2 = (a + T);
    rd = wish(R_1,R_2);
    sigma=inv(rd);

    % Save draws
    if irep > nburn
        beta_draws(irep-nburn,:) = beta;
        gamma_draws(irep-nburn,:) = gamma;
        tau2_draws(irep-nburn,:) = tau2;
        sigma_draws(irep-nburn,:,:) = sigma;
    end
    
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
    end
    
end

toc;