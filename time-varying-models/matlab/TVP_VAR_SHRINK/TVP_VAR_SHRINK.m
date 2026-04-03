% TVP_VAR_SHRINK.m Time varying VAR with stochastic volatility and data-based hierarchical shrinkage priors
% Based on Korobilis (2013) "Data-based priors for VARs with drifting coefficients"
% ***********************************************************
%   VERSION:
%      This version: November 30, 2013
%   COMPATIBILITY: 
%      Written in MATLAB 2013a (64-bit) for Windows 7 (64-bit)
%   AUTHOR: 
%      Dimitris Korobilis
%      Department of Economics, University of Glasgow
%   CONTACT:
%      Remaining errors are mine.
%      For corrections about the code please contact me.
%      Dimitris.Korobilis@glasgow.ac.uk
% --------------------------------------------------------------------------

clear all; close all; clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

addpath('data')
addpath('functions')

%----------------------------PRELIMINARIES---------------------------------
% Set some Gibbs - related preliminaries
nrep = 10000;        % Number of replications
nburn = 1000;       % Number of burn-in-draws
nthin = 10;        % Store every nthin draw
it_print = 100;    % Print in the screen every "it_print"-th iteration

plag = 2;          % plag is number of lags in the VAR part


% Decide on a prior for V (prior variance of alpha / beta[0])
Vprior = 2;       % 1: Jeffrey's prior
                  % 2: Inverse Gamma

% Decide on a prior for Q (state covariance matrix of alpha[t] / beta[t]) 
Qprior = 4;       % 1: Diagonal Q using a simple inverse Gamma prior
                  % 2: Full Q using a simple inverse Wishart prior
                  % 3: Diagonal Q using hard thresholding inverse Gamma prior
                  % 4: Full Q using soft thresholding inverse Gamma prior
%-----------------------------LOAD DATA------------------------------------
load y2.dat;
load yearlab.mat;
y=y2(45:end,:);

[T, p] = size(y);
% ================================| VAR EQUATION |=========================
% Generate lagged y matrix.
y_lag = mlag2(y,plag);
y_lag = y_lag(plag+1:end,:);
[Z, m] = create_RHS(y_lag,p,plag,T);
y = y(plag+1:end,:);
T = size(y,1);
%-------------------------------- PRIORS ----------------------------------
% We need the sizes of some matrices as prior hyperparameters
sizeQ = m; % Size of matrix Q
sizeW = p; % Size of matrix W 
sizeS = 1:p; % Size of matrix S

%-------- Now set prior means and variances (_prmean / _prvar)
% alpha ~ N(0, 4xI)
aa = [zeros(p,1) 0*eye(p) zeros(p,p*(plag-1))]; % Minnesota-type mean
alpha_prmean = aa(:);
alpha_prvar = eye(m);     % It doesn't matter what we put here, since the variance will be updated from the data
ialpha_prvar = inv(alpha_prvar);

% A_0 ~ N(A_OLS, 4Var(A_OLS))
A_0.prmean = zeros(p*(p-1)/2,1);
A_0.prvar = 10*eye(p*(p-1)/2);

% V ~ IG(phi1,phi2)
phi1 = 10;
phi2 = 1;

% log(sigma_0) ~ N(log(sigma_OLS),I_n)
SIGMA_0.prmean = ones(p,1);
SIGMA_0.prvar = 10*eye(p);

% Q ~ iGamma(kappa1,kappa2*tau2)
kappa1 = 8;
kappa2 = .01;

% S ~ iWishart(k2_S*(1+dimension(S)*Var(A_OLS),(1+dimension(S)))
S_prmean = cell(p-1,1);
S_prvar = zeros(p-1,1);
VA = eye(p*(p-1)/2);
ind = 1;
for ii = 2:p
    % S is block diagonal as in Primiceri (2005)
    S_prmean{ii-1} = ((0.1)^2)*(1 + sizeS(ii-1))*VA(((ii-1)+(ii-3)*(ii-2)/2):ind,((ii-1)+(ii-3)*(ii-2)/2):ind);
    S_prvar(ii-1) = 1 + sizeS(ii-1);
    ind = ind + ii;
end

% W ~ iGamma(rho1,rho2)
rho1 = 8;
rho2  = 0.1*ones(p,1);

%========= INITIALIZE MATRICES:
% Specify covariance matrices for measurement and state equations*/
consQ = 0.0001;
consS = 0.1;
consH = 0.01;
consW = 0.1;
consR = 0.0001;
alphatdraw = zeros(m,T);
Qdraw = consQ*eye(m);
Ht = zeros(p,p,T);
Htsd = zeros(p,p,T);
for i = 1:T
    Ht(:,:,i) = eye(p);
    Htsd(:,:,i) = eye(p);
end
Sdraw = consS*eye(p*(p-1)/2);
Sblockdraw = cell(p-1,1);
ijc = 1;
for jj=2:p
    Sblockdraw{jj-1} = Sdraw(((jj-1)+(jj-3)*(jj-2)/2):ijc,((jj-1)+(jj-3)*(jj-2)/2):ijc);
    ijc = ijc + jj;
end
Atdraw = zeros(p*(p-1)/2,T);
Sigtdraw = zeros(p,T);
sigt = kron(ones(T,1),0.01*eye(p));
Wdraw = .01*ones(p,1);
h2 = log(rand(T,p) + 0.001);
Sg2 = 5*ones(T,p);

%========= SAVE POSTERIOR DRAWS
Bt_save = zeros(m,T,round(nrep/nthin));       % Full TVP-VAR coefficients
B0_save = zeros(m,round(nrep/nthin));         % Initial condition
tau2_save = zeros(m,round(nrep/nthin));       % Prior covariance of initial condition
Ht_save = zeros(p,p,T,round(nrep/nthin));     % TVP-VAR covariance matrix
%--------------------------- END OF PRELIMINARIES -------------------------

%====================================== START SAMPLING ========================================
%==============================================================================================
tic; % This is just a timer
disp('Number of iterations');
for irep = 1:nrep + nburn    %  GIBBS iterations starts here
    % Print iterations
    if mod(irep,it_print) == 0
        disp(irep); toc;
    end
    % ===========| Step 1: Sample VAR coefficients
    % Here we split beta[t] = alpha + alpha[t], and sample them independently
    
    % i) sample alpha
    [alphadraw,beta_mean,beta_var] = drawInitCond(y,Z,alphatdraw,Ht,m,p,T,alpha_prmean,ialpha_prvar);    
    % Check alpha for stationarity
%     [alphadraw] = stationarity_check(alphadraw,beta_mean,beta_var,p,plag,m);
   
    % Now sample the prior variance of alpha (called tau2)
    if Vprior == 1
        [tau2,ialpha_prvar] = shrink_Jeffreys(alphadraw,p);
    elseif Vprior == 2
        [tau2,ialpha_prvar] = shrink_IG(alphadraw,p,plag,phi1,phi2);
    else
        error('Wrong specification of Vprior')
    end
    
    % ii) sample time-varying part
    [alphatdraw, Qdraw] = drawTVCoeff(y,Z,Ht,alphadraw,Qdraw,Qprior,tau2,kappa1,kappa2,m,p,plag,T);
    
    % Now create final beta[t] = alpha + alpha[t]
    Btdraw = alphatdraw + repmat(alphadraw,1,T);     
    % Note: we could check for stationarity also each draw of beta[t] = alpha + alpha[t], but this
    % is not advisable using standard algorithms; see Koop and Potter (2012)
    
    % ===========| Step 2: Sample VAR covariance matrix
    % Here we decompose H[t] = inv(A[t])SIGMA[t] x SIGMA[t]'inv(A[t])', and sample A[t] and SIMGA[t]
    % independently
    % Substract from the data y(t), the mean Z x B(t)
    
    % i) Sample A[t]
    yhat = zeros(p,T);
    for i = 1:T
        yhat(:,i) = y(i,:)' - Z((i-1)*p+1:i*p,:)*Btdraw(:,i);  
    end    
    [Atdraw,Sblockdraw] = drawCOVt(yhat,Z,Btdraw,h2,A_0,Sblockdraw,S_prmean,S_prvar,sizeS,p,T);
    
    % ii) Sample SIGMA[t]
    capAt = zeros(p*T,p);
    for i = 1:T       
        capatemp = eye(p);        
        aatemp = Atdraw(:,i);  
        ic=1;   
        for j = 2:p
            capatemp(j,1:j-1) = aatemp(ic:ic+j-2,1)';
            ic = ic + j - 1;
        end
        capAt((i-1)*p+1:i*p,:) = capatemp;
    end        
    [h2,Wdraw] = drawSIGMAt(yhat,capAt,h2,Wdraw,p,plag,T,rho1,rho2,SIGMA_0);
    
    % Create TVP-VAR full covariance matrix H[t]
    sigt = exp(.5*h2);
    Ht = zeros(p,p,T);
    for i = 1:T
        inva = inv(capAt((i-1)*p+1:i*p,:));
        stem = diag(sigt(i,:));
        Hsd = inva*stem;
        Ht(:,:,i) = Hsd*Hsd';
    end
    
    %------------------------SAVE AFTER-BURN-IN DRAWS AND IMPULSE RESPONSES -----------------
    if irep > nburn && mod(irep,nthin)==0
        % Save here draws of the parameters to get means and variances        
        Bt_save(:,:,(irep-nburn)/nthin) = Btdraw;     % full TVP-VAR coefficients
        B0_save(:,(irep-nburn)/nthin) = alphadraw;    % Initial conditions
        tau2_save(:,(irep-nburn)/nthin) = tau2;       % Shrinkage coefficient
        Ht_save(:,:,:,(irep-nburn)/nthin) = Ht;       % TVP-VAR covariance matrix
    end % END saving after burn-in results 
end %END main Gibbs loop (for irep = 1:nrep+nburn)
%=============================GIBBS SAMPLER ENDS HERE==================================
Bt_mean = squeeze(mean(Bt_save,3));
Ht_mean = squeeze(mean(Ht_save,4));

clc;
toc; % Stop timer and print total time


% Plot posterior means
ticks=0:20:floor(T./11)*10;
ticklabels=yearlab(ticks+1);
Bt_mean = squeeze(mean(Bt_save,3));
plot(Bt_mean')
xlim([1 T])
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)



