clear; clc; close all;
% Generate data
[y,x,s_sim,theta_sim,beta_sim,sigma_sim] = sptvp_reg_dgp();
[T, p] = size(x);

x = zscore(x);

% Priors
% 1) beta_0 ~ N(m0,S0)
m0 = zeros(p,1); S0 = 4*eye(p);

% 2) lambda_t ~ Gamma(at, bt)
at = ones(T,p);  a0 = 1e-3;
bt = ones(T,p);  b0 = 1e-3;

% 3) q_t ~ Gamma(ct,dt)
ct = ones(T,p);  c0 = 1e+3;
dt = ones(T,p);  d0 = 1;

% 4) R is fixed
R = .1;

% Initialize vectors
mtt  = zeros(p,T);
mt1t = zeros(p,T);
mtt1 = zeros(p,T);
Stt  = zeros(p,p,T);
Stt1 = zeros(p,p,T);

lambda_t = zeros(T,p);
q_t      = zeros(T,p);
Qtilde   = zeros(p,p,T);
Ftilde   = zeros(p,p,T);

Threshold = 1.0e-20;
maxiter   = 100;
m_old     = ones(p,1);

kappa = 1;    
while kappa < maxiter && norm(mt1t(:,end) - m_old) > Threshold
    m_old           = mt1t(:,end);
    for t = 1:T
        lambda_t(t,:)  = at(t,:)./bt(t,:);
        q_t(t,:)       = ct(t,:)./dt(t,:);
        Qtilde(:,:,t)  = diag(1./(q_t(t,:) + lambda_t(t,:)));
        Ftilde(:,:,t)  = Qtilde(:,:,t)*diag(q_t(t,:));
    end
    
    for t = 1:T
        % Run Kalman filter
        if t==1
            mtt1(:,t)   = Ftilde(:,:,t)*m0;
            Stt1(:,:,t) = Ftilde(:,:,t)*S0*Ftilde(:,:,t)';        
        else            
            mtt1(:,t)   = Ftilde(:,:,t)*mtt(:,t-1);
            Stt1(:,:,t) = Ftilde(:,:,t)*Stt(:,:,t-1)*Ftilde(:,:,t)' + Qtilde(:,:,t);
        end
        Kt              = (Stt1(:,:,t)*x(t,:)')/(x(t,:)*Stt1(:,:,t)*x(t,:)' + R);
        mtt(:,t)        = mtt1(:,t) + Kt*(y(t,:) - x(t,:)*mtt1(:,t));
        Stt(:,:,t)      = (eye(p) - Kt*x(t,:))*Stt1(:,:,t);
    end
    
    mt1t = zeros(p,T);   mt1t(:,t) = mtt(:,t);
    St1t = zeros(p,p,T); St1t(:,:,t) = Stt(:,:,t);
    for t = T-1:-1:1
        C = Stt(:,:,t)/Stt1(:,:,t+1);
        mt1t(:,t)   = mtt(:,t) + C*(mt1t(:,t+1) - mtt1(:,t+1));   
        St1t(:,:,t) = Stt(:,:,t) + C*(St1t(:,:,t+1) - Stt1(:,:,t+1))*C';
    end
    
    
    for t = 1:T
        % Update hyperparameters
        if t == 1
            D           = (mtt(:,t) - m0)*(mtt(:,t) - m0)' + Stt(:,:,t) + S0 - 2*S0 / (Qtilde(:,:,t)*(inv(Stt(:,:,t)) + x(t,:)*inv(R)*x(t,:)') + eye(p));
        else            
            D           = (mtt(:,t) - mtt(:,t-1))*(mtt(:,t) - mtt(:,t-1))' + Stt(:,:,t) + Stt(:,:,t-1) - 2*Stt(:,:,t-1) / (Qtilde(:,:,t)*(inv(Stt(:,:,t)) + x(t,:)*inv(R)*x(t,:)') + eye(p));
        end
%         if t == 1
%             D           = Stt(:,:,t) + mtt(:,t)*mtt(:,t)' + (S0 + m0*m0')*(eye(p) - 2*Ftilde(:,:,t))';
%         else
%             D           = Stt(:,:,t) + mtt(:,t)*mtt(:,t)' + (Stt(:,:,t-1) + mtt(:,t-1)*mtt(:,t-1)')*(eye(p) - 2*Ftilde(:,:,t))';
%         end
        for i = 1:p
            at(t,i)     = a0 + 0.5;
            bt(t,i)     = b0 + (mt1t(i,t).^2)/2;
            ct(t,i)     = c0 + 0.5;
            dt(t,i)     = d0 + D(i,i)/2;
        end
%         bt(bt<1e2) = 1e2;
%         dt(dt<1e3) = 1e3;
    end
    kappa = kappa + 1;
end

beta = mt1t';
V    = St1t;


beta_rec1 = zeros(T,p);
beta_rec2 = zeros(T,p);
for t = 50:T
    for i = 1:p
        beta_rec1(t,i) = (x(1:t,i)'*x(1:t,i))\(x(1:t,i)'*y(1:t,:));
    end
    beta_rec2(t,:) = (x(1:t,:)'*x(1:t,:))\(x(1:t,:)'*y(1:t,:));
end

