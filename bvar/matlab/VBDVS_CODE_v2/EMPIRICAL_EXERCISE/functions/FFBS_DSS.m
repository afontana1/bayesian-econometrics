function [beta,beta_0] = FFBS_DSS(y,x,G,H,W,sigma2,beta_0,W_0,gamma_0,lambda_0,lambda_1,phi_0,phi_1)

[T,p] = size(x);

% Storage matrices
a = zeros(p,T); 
R = zeros(p,p,T);  
m = zeros(p,T);  
C = zeros(p,p,T);
beta = zeros(p,T);

% Forward filtering    
for t = 1:T
    if t==1   
        a(:,t) = H(:,t) + G(:,:,t)*(beta_0 - H(:,t));        
        R(:,:,t) = G(:,:,t)*W_0*G(:,:,t)' + W(:,:,t);
    else
        a(:,t) = H(:,t) + G(:,:,t)*(m(:,t-1) - H(:,t));
        R(:,:,t) = G(:,:,t)*C(:,:,t-1)*G(:,:,t)' + W(:,:,t); 
    end
    
    % Update equations
    Rx        = R(:,:,t)*x(t,:)';
    Kg        = Rx/(x(t,:)*Rx + sigma2);
    m(:,t)    = a(:,t) + Kg*(y(t,:) - x(t,:)*a(:,t));
    C(:,:,t)  = R(:,:,t) - Kg*(x(t,:)*R(:,:,t));
end

% Backward sampling
beta(:,T) = m(:,T) + chol(C(:,:,T))'*randn(p,1);
    
for t = T-1:-1:1
    B  = (C(:,:,t)*G(:,:,t)')/R(:,:,t+1);   
    mm = m(:,t) + B*(beta(:,t+1) - a(:,t+1));
%     CC = C(:,:,t) - B*G(:,:,t)*C(:,:,t);
    CC = C(:,:,t);
    beta(:,t) = mm + chol(CC)'*randn(p,1);
end
% m0     = gamma_0*phi_0;
% C0     = diag(gamma_0.*lambda_1./(1 - phi_1.^2) + (1-gamma_0).*lambda_0);
% G0     = diag(gamma_0.*phi_1);
% B0     = (C0*G0)/R(:,:,1);
% beta_0 = m0 + B0*(beta(:,1) - a(:,1));

beta_0  = gamma_0 .* (phi_0 + sqrt(lambda_1./(1 - phi_1.^2)).*randn(p,1)) + (1 - gamma_0) .* sqrt(lambda_0).*randn(p,1);