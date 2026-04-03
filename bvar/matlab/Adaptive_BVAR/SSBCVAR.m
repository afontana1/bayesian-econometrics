function [Y_forc,B_post,SIGMA_post,C_post,pipB,pipC] = SSBCVAR(Y,stdata,p,delta,lambda,theta,V_prior,lambda_bmj,pbj,phbj,a_pr,b_pr,h,ndraws)

% SSBCVAR: Spike and Slab Bayesian Compressed Vector AutoRegression
% Based on Korobilis and Pettenuzzo (2016)
% =========================================================================
% Date: 18 September, 2016
% =========================================================================


disp(['Now running Adaptive VAR pbj = ' num2str(pbj)])
% ======================| Set up and estimate VAR |========================  
[T, M] = size(Y);       % Dimensions of VAR
N =  M*p + 1;           % Number of VAR coefficients in each M equations

if stdata == 1
    [Y,mm,ss] = standard(Y);
else
    mm = zeros(1,M);
    ss = ones(1,M);
end

% Take lags, and correct observations
Ylag = mlag2(Y,p);
Ylag = Ylag(p+1:end,:);
T = T-p;
X = [ones(T,1) Ylag];
X_new = X;
Y = Y(p+1:end,:);

% ==============| Start computation
% Storage matrices
pipB = zeros(N,M);   
pipC = zeros(M,M);
B_post = zeros(N,M);  
C_post = eye(M);
sigma = zeros(M,1);
resid = zeros(T,M-1);

for irep = 1:M
    %disp([num2str(irep),' out of ',num2str(M)]);
    if mod(round(100*irep/M),10)==0
        fprintf('%d %% \t',round(100*irep/M))
    end
  
    prior_bj = [1*ones(1,1); pbj*ones(N-1,1) ; pbj*ones(M,1)];
%     prior_bj(1 + irep) = 1; % leave AR(1) coeffs unrestricted
    
    % Prior variance on VAR coefficients, beta(-j)
    prior_mbmj = zeros(N+M,length(lambda_bmj)); prior_Vbmj = zeros(N+M,length(lambda_bmj));
    for ii = 1:length(lambda_bmj)
        [prior_mbmj(:,ii),prior_Vbmj(:,ii)] = Minnesota_SSBCVAR(Y,X,p,delta,lambda_bmj(ii),theta,V_prior,T,M,N,irep);
    end
    % Prior variance on VAR coefficients of interest, beta(j) 
    [prior_mb,prior_Vb] = Minnesota_SSBCVAR(Y,X,p,delta,1,theta,V_prior,T,M,N,irep);
    %%%%%%%%%%%%%%%%%%%%%%%%%%
    % This simple tweak will turn the prior for beta(j) to a plain
    % hierarchical prior without the Minnesota moments
    %prior_Vb(prior_bj==4) = 1;
    %prior_Vb(prior_bj==2) = 1; %V_prior;
    %%%%%%%%%%%%%%%%%%%%%%%%%%
    [beta_means,~,lambdaj,~] = scalable_regression(Y(:,irep),X_new,0.01,0.01,prior_mb,prior_Vb,prior_mbmj,prior_Vbmj,lambda,prior_bj,phbj,a_pr,b_pr);
    
    % Create RHS variables for next VAR equation and compute sigma2
    resid(:,irep) = Y(:,irep) - [ones(T,1),Ylag,resid(:,1:irep-1)]*beta_means;
    sigma2        = (resid(:,irep)'*resid(:,irep))/(T);

    if stdata==1
        X_new = [X_new, zscore(resid(:,irep))];
    else
        X_new = [X_new, resid(:,irep)];
    end
    
    B_post(1:end,irep) = beta_means(1:N);
    pipB(1:end,irep) =  lambdaj(1:N);
    if irep>1
        C_post(irep,1:irep-1) = beta_means(N+1:end);
        pipC(irep,1:irep-1)   = lambdaj(N+1:end);
    end
    sigma(irep,1) = sigma2;
end

SIGMA_post = C_post*diag(sigma)*C_post';

% Matrices in companion form   
By = [B_post(2:end,:)'; eye(M*(p-1)) , zeros(M*(p-1),M)];   
if max(abs(eig(By)))>=1
    warning('Non stationarity')
end

Sy = zeros(M*p,M*p);
Sy(1:M,1:M) = SIGMA_post;
miu = zeros(M*p,1);
miu(1:M,:) = B_post(1,:)';

% -------| STEP 3: Prediction   
Y_pred = zeros(ndraws,M,h); % Matrix to save prediction draws
    
% Now do prediction using standard formulas (see Lutkepohl, 2005)    
VAR_MEAN = 0;
VAR_VAR = 0;
    
X_FORE = [Y(end,:) X(end,2:M*(p-1)+1)];
BB = speye(M*p);
for ii = 1:h % not very efficient, By^(ii-1) can be defined once 
    VAR_MEAN =  VAR_MEAN + BB*miu;
    FORECASTS = VAR_MEAN + (BB*By)*X_FORE';
    if ndraws > 1
        VAR_VAR = VAR_VAR + BB*Sy*BB';        
        if det(VAR_VAR)==0
            Y_pred(:,:,ii) = (repmat(FORECASTS(1:M),1,ndraws) +  chol(diag(diag(VAR_VAR(1:M,1:M))))'*randn(M,ndraws))';    
        else
            Y_pred(:,:,ii) = (repmat(FORECASTS(1:M),1,ndraws) +  chol(VAR_VAR(1:M,1:M))'*randn(M,ndraws))';
        end
    else
        Y_pred(:,:,ii) = repmat(FORECASTS(1:M),1,ndraws);
    end
    BB = BB*By;
end

% Store predictive draws/mean
Y_forc = repmat(mm,ndraws,1,h) + repmat(ss,ndraws,1,h).*Y_pred;
Y_forc = permute(Y_forc,[1 3 2]);