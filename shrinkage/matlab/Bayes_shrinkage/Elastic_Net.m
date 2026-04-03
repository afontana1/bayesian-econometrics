% Bayesian Lasso
% CASE I: Simple Hierarchical Lasso


clear all;
clc;
tic;

addpath('generators')

%-----------------Generate artificial data
T = 30; % Set sample size
p = 40;  % Set maximum number of predictors
x = randn(T,p);
% Set the coefficients only of relevant predictors
b1_sim = 0.9;
b2_sim = 1.1;
b4_sim = 0.7;
b7_sim = 0.8;
sigma_sim = 0.5; % standard deviation of the regression
%now you are ready to simulate y
y = b1_sim*x(:,1) + b2_sim*x(:,2) + b4_sim*x(:,4) + b7_sim*x(:,7) + sigma_sim*randn(T,1);
%--------------------------------------------------------------------------

% Standardize the data and demean y as it is required
x = standardize(x);
y = y-mean(y);

T = size(x,1); % time series observations
p = size(x,2); % maximum nubmer of predictors

% ----------------Gibbs related preliminaries
nsave = 10000;
nburn = 10000;
ntot = nsave + nburn;

beta_draws = zeros(nsave,p);
tau2_draws = zeros(nsave,p);
lambda2_1_draws = zeros(nsave,1);
lambda2_2_draws = zeros(nsave,1);
sigma2_draws = zeros(nsave,1);
% ----------------Set priors
% lambda2_1 ~ Gamma(r1,d1)
r_1 = 1;
delta_1 = 1.78;

% lambda2_2 ~ Gamma(r2,d2)
r_2 = 1;
delta_2 = 1.78;

% Get OLS quanities from the full model (only if degrees of freedom allow this)
if T>p
    beta_OLS = inv(x'*x)'*(x'*y);
    SSE_OLS = (y - x*beta_OLS)'*(y - x*beta_OLS);
    sigma2_OLS = SSE_OLS/(T-(p-1));
end

% Initialize parameters
beta = 0*ones(p,1); %beta_OLS;
tau2 = 4*ones(p,1);
tau2_inverse = 1./tau2;
lambda2_1 = 0.1;
lambda2_2 = 0.1;
V_EN = diag(1./(tau2_inverse + sqrt(lambda2_2)));
sigma2 = 0.1; %sigma2_OLS;


%==========================================================================
%====================| GIBBS ITERATIONS START HERE |=======================
disp('Now you are running the Bayesian Elastic Net')
for irep = 1:ntot
    if mod(irep,5000)==0
        disp(['Iteration: ' num2str(irep) ' of ' num2str(ntot) '. Please wait a few seconds...'])
    end
    
    % 1. Update beta from Normal
    A = inv(x'*x + inv(V_EN));
    post_mean_beta = A*x'*y; %#ok<*MINV>
    post_var_beta = sigma2*A;
    beta = Draw_Normal(post_mean_beta,post_var_beta);
    
    % 2. Update tau2_j from Inverse Gaussian
    for j = 1:p
        a1 = (lambda2_1*sigma2)./(beta(j,1).^2);
        a2 = lambda2_1;
        tau2_inverse(j,1) = Draw_IG(sqrt(a1),a2);
        tau2(j,1) = 1/tau2_inverse(j,1);
    end
    
    % Now that we have the new estimate of tau2, update V_L (the prior
    % covariance matrix of beta)
    V_EN = diag(1./(tau2_inverse + sqrt(lambda2_2)) + 1e-15);
    
    % 3. Update lambda2_1 from Gamma
    ba1 = p + r_1;
    ba2 = 0.5*sum(tau2) + delta_1;
    lambda2_1 = Draw_Gamma(ba1,ba2);
    
    % 4. Update lambda2_2 from Gamma
    bb1 = p/2 + r_2;
    bb2 = 0.5*sum((beta.^2))./sigma2 + delta_2;
    lambda2_2 = Draw_Gamma(bb1,bb2);
    
    % 5. Update sigma2 from Inverse Gamma
    c1 = (T-1+p)/2;
    PSI = (y-x*beta)'*(y-x*beta);
    c2 = 0.5*PSI + 0.5*(beta'/V_EN)*beta;
    sigma2 = Draw_iGamma(c1,c2);
    
    % Save draws
    if irep > nburn
        beta_draws(irep-nburn,:) = beta;
        tau2_draws(irep-nburn,:) = tau2;
        lambda2_1_draws(irep-nburn,:) = lambda2_1;
        lambda2_2_draws(irep-nburn,:) = lambda2_2;
        sigma2_draws(irep-nburn,:) = sigma2;
    end
    
end
toc;

% Now print some results
clc;
disp('TRUE VALUE OF BETA')
disp('    ')
beta_true = zeros(1,p);
beta_true(1,[1 2 4 7]) = [b1_sim b2_sim b4_sim b7_sim];
disp(beta_true)
disp('POSTERIOR MEAN OF BETA')
disp('    ')
disp(mean(beta_draws))
if T>p
    disp('OLS ESTIMATE OF BETA')
    disp('    ')
    disp(beta_OLS')
end
disp('    ')
disp('    ')
disp('    ')
disp('TRUE VALUE SIGMA2')
disp('    ')
disp(sigma_sim*sigma_sim)
disp('POSTERIOR MEAN OF SIGMA2')
disp('    ')
disp(mean(sigma2_draws))
disp('    ')
disp('    ')
disp('    ')
disp('THE DIAGONAL ELEMENTS OF THE ESTIMATED PRIOR COVARIANCE MATRIX OF BETA ARE')
disp('    ')
tau2_mean = mean(tau2_draws,1);
lambda2_2_mean = mean(lambda2_2_draws,1);
disp(1./(1./tau2_mean + sqrt(lambda2_2_mean)))

