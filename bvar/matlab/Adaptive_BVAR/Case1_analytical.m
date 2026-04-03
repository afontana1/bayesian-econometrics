function [beta_means,beta_vars,sigma2,lambdas] = Case1_analytical(y_til,X_til,y_star,alpha,x_new,a,b,m_bj,V_bj,m_bmj,V_bmj,lambda,prior_bj,phbj,a_pr,b_pr)

opt = optimset('Display','off');

% Check lambda here
if isempty(lambda)       
    if prior_bj == 2
        lambda = 0.1;  
    elseif prior_bj == 3
        lambda = 1;
    elseif prior_bj == 4
        lambda = 1; 
    else
        lambda = 1;
    end
end

[n,p] = size(X_til);

ML = zeros(size(m_bmj,2),1);
if size(m_bmj,2)>1
    for ii = 1:size(m_bmj,2)
        cov_mat   =  (b/a)*(eye(n) + X_til*V_bmj{ii,1}*X_til');
        ML(ii) = mvtpdf( (y_til-X_til*m_bmj(:,ii)), corrcov(cov_mat), 2*a);
    end
    [~,mm2] = max(ML);
    m_bmj = m_bmj(:,mm2);  V_bmj = V_bmj{mm2,1};
else
    m_bmj = m_bmj(:,1);  V_bmj = V_bmj{1,1};
end

% Estimate the predictive mean mu of rotated regression
inv_V_prior    = V_bmj\eye(p);
V_overline_inv = inv_V_prior + X_til'*X_til;
V_overline     = V_overline_inv\eye(p);
mu_overline    = V_overline*(inv_V_prior*m_bmj + X_til'*y_til);
mu             = x_new*mu_overline;

% Estimate sigma2 of original regression, and predictive variance tau2 of rotated regression
a_overline = a + n/2;
b_overline = b + 0.5*(y_til'*y_til + m_bmj'*inv_V_prior*m_bmj - mu_overline'*V_overline_inv*mu_overline);
sigma2     = (b_overline/a_overline);
tau2       = sigma2*(1+x_new*V_overline*x_new');

if prior_bj == 2         % CASE 1: SPIKE AND SLAB
    m_1 = alpha*m_bj + mu;
    V_1 = (alpha*alpha*V_bj + tau2);
    m_0 = mu;
    V_0 = tau2;
    l_1 = normpdf(y_star,m_1,sqrt(V_1));
    l_0 = normpdf(y_star,m_0,sqrt(V_0));
    
    lambda_j = lambda*l_1/((1-lambda)*l_0 + lambda*l_1);
elseif prior_bj == 3         % CASE 2: LASSO
    iX2 = 1./(alpha*alpha);
    b_ols = (y_star-mu)/alpha;
    v2 =  tau2 * iX2;
    v = sqrt(v2);
    mu_minus = b_ols + lambda*(1/sqrt(tau2))*v2;
    mu_plus = b_ols - lambda*(1/sqrt(tau2))*v2;
       
    lpdfmin  = log(normpdf(0,mu_minus,v) + 1e-20);
    lpdfplus = log(normpdf(0,mu_plus,v) + 1e-20);
    lcdfmin  = log(normcdf(-mu_minus/v,0,1) + 1e-20);
    lcdfplus = log(normcdf(mu_plus/v,0,1) + 1e-20);
    
    lambda_j = 1 /(1+exp(lcdfplus - lpdfplus - lcdfmin + lpdfmin));
elseif prior_bj == 4         % CASE 3: N-Jeffreys
    %lambda_j = max([1e-20;((y_star-mu-alpha*m_bj)^2 - tau2)/(alpha*alpha*V_bj)]); % lambda_j is between 0 and Inf
    lambda_j = min([max([1e-20;((y_star-mu-alpha*m_bj)^2 - tau2)/(alpha*alpha*V_bj)]);1]); % lambda_j is between 0 and 1
    V_bj = lambda_j*V_bj;
elseif prior_bj == 5         % CASE 4: MINNESOTA
    V_bj = 1;
    if phbj == 1
        lambda_j = lambda;
    elseif phbj == 2
        rep = length(lambda);
        m_1 = alpha*m_bj + mu;   
        V_1 = (alpha*alpha*lambda*V_bj + tau2);
        l_1 = normpdf(y_star*ones(rep,1),m_1*ones(rep,1),sqrt(V_1));
        [~,tmp] = max(l_1);
        lambda_j = lambda(tmp);
    elseif phbj == 3
        a_l = 1; b_l = 0.001;
        lambda_j = (b_l + ((y_star - alpha*m_bj - mu).^2 - tau2)/(2*alpha*alpha*V_bj) )/(a_l - 0.5);
        lambda_j = max(lambda_j,1e-20);
        lambda_j = min(lambda_j,0.01);
    end
    V_bj = lambda_j*V_bj;
elseif prior_bj == 6         % CASE 3: N-G(a_pr,b_pr)  
    f_= @(lam)-0.5*log(tau2+alpha^2*lam*V_bj) - 0.5*((y_star-mu-alpha*m_bj)^2)./(tau2+alpha^2*lam*V_bj) + (a_pr-1)*log(lam) - b_pr*lam;
    for ii=1:5
        %[lambda_tmp(ii,1),f_value(ii,1)] = fminsearch(@(lam)-f_(lam),rand);
        [lambda_tmp(ii,1),f_value(ii,1)] = fmincon(@(lam)-f_(lam),rand,[],[],[],[],1e-20,1,[],opt); % lambda_j is between 0 and 1
    end
    [~,jj]=sort(f_value);
    lambda_j = lambda_tmp(jj(end));
    V_bj = lambda_j*V_bj;
else
    lambda_j = 1;   
end

% Posterior moments under Normal prior, N(m_bj,V_bj)
psi_j = 1/((1/V_bj)+alpha*alpha/tau2);
m_j   = psi_j*((1/V_bj)*m_bj + alpha*(y_star-mu)/tau2);

if prior_bj == 1 || prior_bj == 4 || prior_bj == 5 || prior_bj == 6
    beta_j_mean = m_j;
    beta_j_var  = psi_j;
elseif prior_bj == 2
    beta_j_mean = (1-lambda_j)*0 + lambda_j*m_j;
    beta_j_var  = ((1-lambda_j)^2)*0 + (lambda_j^2)*psi_j;
elseif prior_bj == 3
    beta_j_mean = b_ols + lambda*(1/sqrt(tau2))*v2*(lambda_j-1+lambda_j);
    beta_j_var  = v2;        
end

% Store posterior means and variances
beta_means = beta_j_mean;
beta_vars  = beta_j_var;
lambdas = lambda_j;
