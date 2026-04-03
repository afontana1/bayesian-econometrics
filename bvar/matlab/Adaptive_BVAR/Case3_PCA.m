function [beta_means,beta_vars,lambdas] = Case3_PCA(y_til,X_til,y_star,alpha,x_new,sigma2,psi,a,b,V_bj,lambda,prior_bj,r_min,r_max)

[n,p] = size(X_til);

muPCA = zeros(r_max-r_min+1,1); tau2PCA = zeros(r_max-r_min+1,1); BIC = zeros(r_max-r_min+1,1);

[coeff,score,~] = pca(standard(X_til)); % Do PCA
for r = r_min:min([r_max,p])
    L = coeff(:,1:r);
    F = score(:,1:r);  % Factors used for estimation
    
    this_X_til = F; %which is the same as this_X_til = standard(X_til)*L;
    
    this_V_overline_inv = (1/psi)*eye(size(this_X_til,2)) + this_X_til'*this_X_til;
    this_V_overline     = this_V_overline_inv\eye(size(this_V_overline_inv,1));
    this_mu_overline    = this_V_overline*(this_X_til'*y_til);
    
    muPCA(r,1)         = x_new*L*this_mu_overline;
    if ~isempty(sigma2)
        % This is the case when sigma2 is known
        tau2PCA(r,1)        = sigma2*(1+x_new*L*this_V_overline*L'*x_new');
    else
        % This is the case when sigma2 is unknown
        this_a_overline = a + n/2;
        this_b_overline = b + 0.5*(y_til'*y_til - this_mu_overline'*this_V_overline_inv*this_mu_overline);
        tau2PCA(r,1)    = (this_b_overline/this_a_overline)*(1+x_new*L*this_V_overline*L'*x_new');
    end
    
    % Calculate BIC and convert these to model weights
    err_post = (y_til - this_X_til*this_mu_overline);
    BIC(r,1) = log(det(err_post'*err_post/(n))) + (log(n)/(n))*numel(this_mu_overline);
end

PSI     = BIC - min(BIC);
weights_tmp = exp(-.5*PSI) / sum(exp(-.5*PSI)); % - min(BIC) in both numerator and denominator is for stability
% Select the best rather than averaging over them all
weights = weights_tmp == max(weights_tmp);
mu      = muPCA'*weights;          % BMA mu
tau2    = tau2PCA'*weights;      % BMA tau2

if prior_bj == 2        % If spike n' slab, we also need calculation of lambda_j for each coefficient
    m_1 = mu;
    V_1 = (alpha*alpha*V_bj + tau2);
    m_0 = mu;
    V_0 = tau2;
    l_1 = normpdf(y_star,m_1,sqrt(V_1));
    l_0 = normpdf(y_star,m_0,sqrt(V_0));
    
    lambda_j = lambda*l_1/((1-lambda)*l_0 + lambda*l_1);
else
    lambda_j = 1;
end

% Posterior moments under Normal prior, N(0,psi)
m_j   = ( alpha*V_bj*(y_star-mu) )./ (alpha*alpha*V_bj + tau2);
psi_j = ( V_bj*tau2 ) ./ (alpha*alpha*V_bj + tau2);

if prior_bj == 1
    beta_j_mean = m_j;
    beta_j_var  = psi_j;
elseif prior_bj == 2
    beta_j_mean = (1-lambda_j)*0 + lambda_j*m_j;
    beta_j_var  = ((1-lambda_j)^2)*0 + (lambda_j^2)*psi_j;
end

% Store posterior means and variances
beta_means = beta_j_mean;
beta_vars  = beta_j_var;
lambdas = lambda_j;

