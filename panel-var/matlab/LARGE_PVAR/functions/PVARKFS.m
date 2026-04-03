function [theta_new,SIGMA_t_new,f_l] = PVARKFS(y_t,x_t,N,G,M,t,KSI_ALL,sigma_Canova,lambda,kappa)

% SIGMA_t ~ IW(n_0, S_0)
n_0 = (M+2);
V_0 = 4*eye(M);
SIGMA_0 = symmetric(V_0)./(n_0-M-1);

% Initialize matrices
K_state = size(KSI_ALL,2);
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
    % Predict theta[t]
    if irep==1
        theta_pred(:,irep) = zeros(K_state,1);
        R_t = 10*eye(K_state);
    else
        theta_pred(:,irep) = theta_update(:,irep-1);
        R_t = S_t + diag(diag(((1-lambda)./lambda)*S_t));   % This ensures W[t] is diagonal (for identification)
    end
    
    xKSI = x_t((irep-1)*M+1:irep*M,:)*KSI_ALL;    
    y_t_pred(irep,:) = xKSI*theta_pred(:,irep);  % this is one step ahead prediction
    
    % Prediction error
    e_t(:,irep) = y_t(irep,:)' - y_t_pred(irep,:)';  % this is one step ahead prediction error   
        
    % first update SIGMA[t]
    e2_t = ((eye(N*G) + sigma_Canova*x_t((irep-1)*M+1:irep*M,:)*x_t((irep-1)*M+1:irep*M,:)'))\(e_t(:,irep)*e_t(:,irep)');
    % WMD estimator
    if irep == 1
        n_t(irep) = n_0 + 1;  % Degrees of freedom
        a_t = 1/n_t(irep);
        V_t(:,:,irep) = (1-a_t)*V_0 + a_t*( (V_0^(0.5))*(SIGMA_0^(-.5))*e2_t*(SIGMA_0^(-.5))*(V_0^(0.5)) );                                    
    else
        n_t(irep) = kappa*n_t(irep-1) + 1;  % Degrees of freedom
        a_t = 1/n_t(irep);
        V_t(:,:,irep) = kappa*V_t(:,:,irep-1) + e2_t/(xKSI*R_t*xKSI' + eye(M));
%         S1 = sqrtm(V_t(:,:,irep-1));
%         S2 = (SIGMA_t(:,:,irep-1)^(-.5));
%         V_t(:,:,irep) = (1-a_t)*V_t(:,:,irep-1) + a_t*( S1*S2*e2_t*S2*S1 );
    end
    SIGMA_t(:,:,irep) = symmetric(V_t(:,:,irep))/(n_t(irep)-M-1);
    
    % Update theta[t]  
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

% Get predictive likelihood of observation at time t
f_l = mvnpdfs(e_t(:,end),0*e_t(:,end),KV);
