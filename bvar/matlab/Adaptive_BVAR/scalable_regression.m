function [beta_means,beta_vars,lambdas,sigma2] = scalable_regression(y,X,a,b,m_bj,V_bj,prior_mbmj,prior_Vbmj,lambda,prior_bj,phbj,a_pr,b_pr)

[n,p] = size(X);

p_mean = prior_mbmj;
p_var  = prior_Vbmj;

beta_means   = zeros(p,1);
beta_vars    = zeros(p,1);
lambdas      = zeros(p,1);
sigma2_means = zeros(p,1);

nonzeros = 1:p:(p-1)^2;
for j = 1:p
    m_bmj = p_mean(1:p,:); m_bmj(j,:) = [];
    V_mbj2 = p_var(1:p,:); V_mbj2(j,:) = []; 
    V_mbj = cell(size(V_mbj2,2),1);
    for ii = 1:size(V_mbj2,2)
        Vtemp = spalloc(p-1,p-1,p-1);
        Vtemp(nonzeros) = V_mbj2(:,ii);
        V_mbj{ii,1} = Vtemp;
    end
    
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Step 1. Rotate the data
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   
    q1    = X(:,j)./norm(X(:,j));
    tmp   = randn(n,p-1);
    [Q,~] = qr([q1 tmp]);
    Q2    = Q(:,2:end);
        
    % Define X_{(-j)}
    X_diff = X; X_diff(:,j) = [];
    
    % Define matrices for the rotated/rescaled regression model
    y_til  = Q2'*y;
    y_star = q1'*y;
    X_til  = Q2'*X_diff;
    x_new  = q1'*X_diff;
    alpha  = norm(X(:,j));
    
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Step 2. & Step 3.
    % Estimate \mu and \tau^2 for p(y_new | y_til) ~ N(\mu,\tau^2) &
    % Estimate beta_j from its posterior
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    [beta_means(j,1),beta_vars(j,1),sigma2_means(j,1),lambdas(j,1)] = Case1_analytical(y_til,X_til,y_star,alpha,x_new,a,b,m_bj(j),V_bj(j),m_bmj,V_mbj,lambda,prior_bj(j),phbj,a_pr,b_pr);  
end

sigma2 = mean(sigma2_means);
