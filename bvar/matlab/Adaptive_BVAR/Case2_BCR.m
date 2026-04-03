function [beta_means,beta_vars,sigma,lambdas] = Case2_BCR(y_til,X_til,y_star,alpha,x_new,sigma2,a,b,m_bj,V_bj,psi,lambda,prior_bj,m_min,m_max,RP_type,K)

% Check lambda here
if isempty(lambda)       
    if prior_bj == 2
        lambda = 0.5;  
    elseif prior_bj == 3
        lambda = 5;
    elseif prior_bj == 4
        lambda = 0.1; 
    else
        lambda = 1;
    end
end

muBCR = zeros(K,1); tau2BCR = zeros(K,1); BIC = zeros(K,1); lmarg_lik = zeros(K,1); sigma_new = zeros(K,1);
[n,p] = size(X_til);

for k = 1:K
    this_m = randi([m_min,min([m_max,p])],1,1);
    THETA  = genRP(RP_type,this_m,p);  % Generate Random Projection    
    this_X_til = X_til*THETA';
    this_V_overline_inv = (1/psi)*eye(size(this_X_til,2)) + this_X_til'*this_X_til;
    this_V_overline     = this_V_overline_inv\eye(size(this_V_overline_inv,1));
    this_mu_overline    = this_V_overline*(this_X_til'*y_til);
    muBCR(k,1)          = x_new*THETA'*this_mu_overline;
    if ~isempty(sigma2)
        % This is the case when sigma2 is known
        tau2BCR(k,1)        = sigma2*(1+x_new*THETA'*this_V_overline*THETA*x_new');
    else
        % This is the case when sigma2 is unknown
        this_a_overline = a + n/2;
        this_b_overline = b + 0.5*(y_til'*y_til - this_mu_overline'*this_V_overline_inv*this_mu_overline);
        sigma_new(k,1)  = (this_b_overline/this_a_overline);
        tau2BCR(k,1)    = (this_b_overline/this_a_overline)*(1+x_new*THETA'*this_V_overline*THETA*x_new');
    end
    
    % Calculate BIC and convert these to model weights
%     err_post = (y_til - this_X_til*this_mu_overline);    
    BIC(k,1) = log(sigma_new(k,1)) + (log(n)/n)*numel(this_mu_overline);
    
%     % Calculate log marginal likelihood
%     lmarg_lik(k,1) = a*log(b) + log(gamma(this_a_overline)) +0.5*log(det(this_V_overline)) -0.5*log(det((1/psi)*eye(size(this_X_til,2)))) - this_a_overline*log(this_b_overline);
%     lmarg_lik(k,1) = a*log(b) + 0.5*log(det(this_V_overline)) -0.5*log(det((1/psi)*eye(size(this_X_til,2)))) - this_a_overline*log(this_b_overline);
end

PSI     = BIC - min(BIC);
weights = exp(-.5*PSI) / sum(exp(-.5*PSI)); % - min(BIC) in both numerator and denominator is for stability
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% % Try using marginal likelihood instead
% weights = exp(lmarg_lik - min(lmarg_lik))/sum(exp(lmarg_lik - min(lmarg_lik)));
% % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

mu      = muBCR'*weights;        % BMA mu
tau2    = tau2BCR'*weights;      % BMA tau2
sigma   = sigma_new'*weights;

if prior_bj == 2        % If spike n' slab, we also need calculation of lambda_j for each coefficient
    m_1 = mu;
    V_1 = (alpha*alpha*V_bj + tau2);
    m_0 = mu;
    V_0 = tau2;
    l_1 = normpdf(y_star,m_1,sqrt(V_1));
    l_0 = normpdf(y_star,m_0,sqrt(V_0));
    
    lambda_j = lambda*l_1/((1-lambda)*l_0 + lambda*l_1);
elseif prior_bj == 3
    iX2 = 1./(alpha*alpha);
    b_ols = (y_star-mu)/alpha;
    v2 =  tau2 * iX2;
    v = sqrt(v2);   
    mu_minus = b_ols + lambda*(1/sqrt(tau2))*v2;
    mu_plus = b_ols - lambda*(1/sqrt(tau2))*v2;
       
    lpdfmin  = log(normpdf(0,mu_minus,v) + 1e-40);
    lpdfplus = log(normpdf(0,mu_plus,v) + 1e-40);
    lcdfmin  = log(normcdf(-mu_minus/v,0,1) + 1e-40);
    lcdfplus = log(normcdf(mu_plus/v,0,1) + 1e-40);                
    
    lambda_j = 1 /(1+exp(lcdfplus - lpdfplus - lcdfmin + lpdfmin)); 
elseif prior_bj == 4
    lambda_j = lambda; 
    V_bj = lambda_j*V_bj;   
else   
    lambda_j = 1;
end

% Posterior moments under Normal prior, N(0,V_bj)
% m_j   = ( alpha*V_bj*(y_star-mu) )./ (alpha*alpha*V_bj + tau2);
% psi_j = ( V_bj*tau2 ) ./ (alpha*alpha*V_bj + tau2);

psi_j = 1/((1/V_bj)+alpha*alpha/tau2);
m_j   = psi_j*((1/V_bj)*m_bj + alpha*(y_star-mu)/tau2);

if prior_bj == 1
    beta_j_mean = m_j;
    beta_j_var  = psi_j;
elseif prior_bj == 2
    beta_j_mean = (1-lambda_j)*0 + lambda_j*m_j;
    beta_j_var  = ((1-lambda_j)^2)*0 + (lambda_j^2)*psi_j;
elseif prior_bj == 3
    beta_j_mean = b_ols + lambda*(1/sqrt(tau2))*v2*(lambda_j-1+lambda_j);
    beta_j_var  = v2;
elseif prior_bj == 4
    beta_j_mean = m_j;
    beta_j_var  = psi_j;      
end

% Store posterior means and variances
beta_means = beta_j_mean;
beta_vars  = beta_j_var;
lambdas = lambda_j;

