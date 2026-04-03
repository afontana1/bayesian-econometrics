function [beta_save,sigma_save] = CJ(y,X,ngibbs,nburn)

[T,p] = size(X);

% Some useful matrices for the time-varying parameters
Tp        = T*p;   
H         = speye(Tp,Tp) - sparse(p+1:Tp,1:(T-1)*p,ones(1,(T-1)*p),Tp,Tp);
bigG      = SURform(X);

% Priors for TVPs
invQ = 10*ones(p,1);


% initialize volatility parameters
h        = ones(T,1);
sigma_t  = exp(h);  
sig      = 0.1;

%% ========|STORAGE MATRICES:
beta_save  = zeros(ngibbs,T,p);
sigma_save = zeros(ngibbs,T);
%% ======================= BEGIN MCMC ESTIMATION =======================
tic;
disp('Now you are running TVPAR');
for iter = 1: (ngibbs + nburn)      
%     if mod(iter,(ngibbs + nburn)/100) == 0
%         if mod(iter,(ngibbs + nburn)/10) == 0
%             fprintf('%d %% \r',round(100*(iter/(ngibbs + nburn))));
%         else
%             fprintf('%d %% \t',round(100*(iter/(ngibbs + nburn))));
%         end
%     end
    
    %% Sample beta_t
    invW = sparse(1:Tp,1:Tp,[(1/10)*ones(p,1); repmat(invQ,T-1,1)]');
    DD = H'*invW*H;
    GinvOmega11 = bigG'*spdiags(1./sigma_t,0,T,T);
    GinvOmega11G = GinvOmega11*bigG;
    invP = DD + GinvOmega11G;
    C = chol(invP);                         % so that C'*C = invP
    betahat = C\(C'\(GinvOmega11*y));
    beta = betahat + C\randn(Tp,1);         % C is upper triangular  
    betaD = H*beta;
    
    %% sample Q
    nu02 = 3;  S02 = 0.05*ones(p,1);
    newnu2 = nu02 + (T-1)/2;
    e2 = reshape(betaD,p,T);
    newS2 = S02 + sum(e2(:,2:end).^2,2)/2;
    invQ = gamrnd(newnu2,1./newS2);        
    
    %% Sample sigma2_t
    yhat = y - bigG*beta;
    ystar  = log(yhat.^2 + 1e-6);        
    [h, ~] = SVRW(ystar,h,sig,4);  % log stochastic volatility
    sigma_t  = exp(h);
    r1 = 1 + T - 1;   r2 = 0.1 + sum(diff(h).^2)';
    sig = 1./gamrnd(r1./2,2./r2);   % sample state variance of log(sigma_t.^2)        
    
    
    %% Save draws
    if iter > nburn
        beta_save(iter-nburn,:,:) = reshape(beta,p,T)';
        sigma_save(iter-nburn,:) = sigma_t;
    end   
end