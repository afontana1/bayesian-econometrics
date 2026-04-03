% This code implements the model selection in a TVP-VAR.

clear all;
clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

% Add path of random number generators
addpath('functions')

%-----------------------------LOAD DATA------------------------------------
% Load Korobilis (2008) quarterly data
load ydata.dat;

Y = ydata;
%----------------------------PRELIMINARIES---------------------------------
% Set some Gibbs - related preliminaries
nrep = 1;  % Number of replications
nburn = 0;   % Number of burn-in-draws
nthin = 1;   % Consider every thin-th draw (thin value)
it_print = 100;  %Print in the screen every "it_print"-th iteration

% Number of observations and dimension of Y
t = size(Y,1);
p = size(Y,2);
plag = 4; % plag is number of lags in the VAR part
nfore = 8; %forecasts ahead          
numa = p*(p-1)/2;
% ===================================| VAR EQUATION |=========================
% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Y,plag); % Y is [T x m]. ylag is [T x (nk)]
% Form RHS matrix X_t = [1 y_t-1 y_t-2 ... y_t-k] for t=1:T
ylag = ylag(plag+1:t,:);

m = p + plag*(p^2); % m is the number of elements in the state vector
% Create X_t matrix as in Primiceri equation (4). Of course I have reserved
% "X" for the data I use to extract factors, hence name this matrix "Z".
Z = zeros((t-plag)*p,m);
for i = 1:t-plag
    ztemp = eye(p);
    for j = 1:plag        
        xtemp = ylag(i,(j-1)*p+1:j*p);
        xtemp = kron(eye(p),xtemp);
        ztemp = [ztemp xtemp];  %#ok<AGROW>
    end
    Z((i-1)*p+1:i*p,:) = ztemp;
end

X = [ones(t-plag,1) ylag];

% Redefine VAR variables y
y = Y(plag+1:t,:)';
%yearlab = yearlab(plag+1:t);

% Time series observations
t=size(y,2);

%========= PRIORS:
%-------- Now set prior means and variances (_prmean / _prvar)
% B_0 ~ N(B_OLS, 4Var(B_OLS))
B_0_prmean = zeros(m,1);
B_0_prvar = 1*eye(m);

% Note that for IW distribution I keep the _prmean/_prvar notation,
% but these are scale and shape parameters...
% Q ~ IW(k2_Q*size(subsample)*Var(B_OLS),size(subsample))
Q_prmean = (0.1)*(1 + m)*eye(m);
Q_prvar = 1 + m;

% gamma_j ~ Bernoulli(1,p_j), for j = 1,...,m
p_j = 0.5*ones(m,1);
gamma = ones(m,1);

% sigma ~ iWishart(a,eta)
a = 0;
eta = 1*eye(p);
eta_inv = 0*inv(eta);

%========= INITIALIZE MATRICES:
% Specify covariance matrices for measurement and state equations*/
consQ = 0.0001;
Qdraw = consQ*eye(m);
sigma = 0.1*eye(p);
rd = inv(sigma);       
% Storage matrices for posteriors and stuff
Bt_postmean = zeros(m,t);
Qmean = zeros(m,m);
gamma_draws = zeros(nrep,m);
sigma_draws = zeros(nrep,p,p);
%----------------------------- END OF PRELIMINARIES ---------------------------

%====================================== START SAMPLING ========================================
%==============================================================================================
tic; % This is just a timer
disp('Number of iterations');

for irep = 1:nrep + nburn    % GIBBS iterations starts here
    % Print iterations
    if mod(irep,it_print) == 0
        disp(irep);toc;
    end
    % -----------------------------------------------------------------------------------------
    %   STEP I: Sample B from Normal
    % -----------------------------------------------------------------------------------------
    [Btdrawc,log_lik] = carter_kohn(y,Z*diag(gamma),sigma,Qdraw,m,p,t,B_0_prmean,B_0_prvar);
    Btdraw = Btdrawc;

    Btemp = Btdraw(:,2:t)' - Btdraw(:,1:t-1)';
    sse_2 = zeros(m,m);
    for i = 1:t-1
        sse_2 = sse_2 + Btemp(i,:)'*Btemp(i,:);
    end

    Qinv = inv(sse_2 + Q_prmean);
    Qinvdraw = wish(Qinv,t+Q_prvar);
    Qdraw = inv(Qinvdraw);
    Qchol = chol(Qdraw);
    
    % -----------------------------------------------------------------------------------------
    %   STEP II: Sample gamma from Bernoulli
    % -----------------------------------------------------------------------------------------
    ind_perm = randperm(m)';
    for kk = 1:m
        j = ind_perm(kk);
        if j <= p
        else            
        theta = diag(gamma)*Btdraw;
        theta_j_star = theta;
        theta_j_star_star = theta;
        theta_j_star(j,:) = Btdraw(j,:);
        theta_j_star_star(j,:) = 0;
        x_star = 0;
        x_star_star = 0;
        for i = 1:t
            xtemp1 = (y(:,i) - Z((i-1)*p+1:i*p,:)*theta_j_star(:,i));
            xtemp2 = (y(:,i) - Z((i-1)*p+1:i*p,:)*theta_j_star_star(:,i));
            x_star = x_star + xtemp1'*rd*xtemp1;
            x_star_star = x_star_star + xtemp2'*rd*xtemp2; 
        end   
        c_j = p_j(j)*exp(-1/2*x_star);
        d_j = (1-p_j(j))*exp(-1/2*x_star_star);
        p_j_tilde = c_j / (c_j+d_j);
        gamma(j,1) = bernoullirnd(p_j_tilde);    
        end
    end
    % -----------------------------------------------------------------------------------------
    %   STEP II: Sample SIGMA from inverse-Wishart
    % -----------------------------------------------------------------------------------------        
    sse_2=zeros(p,p);
    for i = 1:t
        theta = Btdraw(:,i).*gamma;
        sse_2 = sse_2 + (y(:,i) - Z((i-1)*p+1:i*p,:)*theta)*(y(:,i) - Z((i-1)*p+1:i*p,:)*theta)';
    end        
    % Draw SIGMA
    R_1 = inv(eta_inv + sse_2);
    R_2 = (a + t);
    rd = wish(R_1,R_2);
    sigma=inv(rd);
    
    %----------------------------SAVE AFTER-BURN-IN DRAWS AND IMPULSE RESPONSES -----------------
    if irep > nburn;
        Bt_postmean = Bt_postmean + Btdraw;
        gamma_draws(irep-nburn,:) = gamma;
        Qmean = Qmean + Qdraw;
        sigma_draws(irep-nburn,:,:) = sigma;
        
        % Now do h-step ahead forecasting
        X_FORE = [y(:,t)' X(t,2:p*(plag-1)+1)];
        beta_fore = (reshape(gamma,p,m/p)'.*reshape(Btdraw(:,t),p,m/p)')';
        miu = [beta_fore(:,1) ; zeros(p*(plag-1),1)];
        BETA_FORE = [beta_fore(:,2:end); eye(p*(plag-1)) zeros(p*(plag-1),p)];
        y_fore = zeros(nfore,p);
        VAR_MEAN = 0;
        for ii = 1:nfore       
            VAR_MEAN =  VAR_MEAN + (BETA_FORE^(ii-1))*miu;   
            FORECASTS = VAR_MEAN + (BETA_FORE^ii)*X_FORE';
            y_fore(ii,:) = FORECASTS(1:p,:)';
        end        
        
    end % END saving after burn-in results 
end %END main Gibbs loop (for irep = 1:nrep+nburn)
clc;
toc; % Stop timer and print total time
%=============================GIBBS SAMPLER ENDS HERE==================================
Bt_postmean = Bt_postmean./nrep;
Qmean = Qmean./nrep;





