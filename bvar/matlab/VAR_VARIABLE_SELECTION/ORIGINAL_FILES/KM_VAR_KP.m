% This code implements the model selection in a VAR with structural breaks,
% following the formulation of Koop and Potter (2007). However, I do not use
% their Poisson prior, but instead I use the geometric prior of Chib (1998).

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
M = 2;                % Number of MAXIMUM break points
                      % Implies that there is a MAXIMUM M+1 regimes                     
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
B_0_prvar = 3*eye(m);

% Note that for IW distribution I keep the _prmean/_prvar notation,
% but these are scale and shape parameters...
% Q ~ IW(k2_Q*size(subsample)*Var(B_OLS),size(subsample))
Q_prmean = (0.001)*eye(m);
Q_prvar = 1 + m;

% Transition matrix probabilities
% pii distr as a Beta(a,b)
aa=8; bb=.1;                      %4. Few breaks prior

% gamma_j ~ Bernoulli(1,p_j), for j = 1,...,m
p_j = 0.5*ones(m,1);

% sigma ~ iWishart(a,eta)
a = 0;
eta = 1*eye(p);
eta_inv = 0*inv(eta);

%========= INITIALIZE MATRICES:
% Transition probability matrix
P(:,:)=0.5.*eye(M+1,M+1);
for i=1:M       
    P(i,i+1)=1-P(i,i);
end

s = [ones(ceil(t/2),1) ; 2*ones(floor(t/2),1)];
dur = zeros(M+1,1);   
dur(1,1)=1;
for i=1:M+1
    dur(i,1) = sum(s==i);
end

% Specify covariance matrices for measurement and state equations*/
consQ = 0.0001;
Qdraw = consQ*eye(m);
gamma = ones(m,1);
sigma = 0.1*eye(p);
rd = inv(sigma);       
% Storage matrices for posteriors and stuff
Bt_postmean = zeros(m,t);
Qmean = zeros(m,m);
gamma_draws = zeros(nrep,m);
sigma_draws = zeros(nrep,p,p);
sdraws = zeros(nrep,t);
Pdraws = zeros(nrep,M+1,M+1);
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
    %   STEP II: Sample B using Carter and Kohn (1994)
    % -----------------------------------------------------------------------------------------
    [Btdrawc,vv] = carter_kohn_KP(y,Z*diag(gamma),sigma,Qdraw,m,p,t,s,B_0_prmean,B_0_prvar);
    Btdraw = Btdrawc;
    
    sse_2 = zeros(m,m);
    for i = 1:t-1
        sse_2 = sse_2 + vv((i-1)*m+1:i*m,:); %sse for theta state equation
    end

    Qinv = inv(sse_2 + Q_prmean);
    Qinvdraw = wish(Qinv,t+Q_prvar);
    Qdraw = inv(Qinvdraw);
    Qchol = chol(Qdraw);
    
    % -----------------------------------------------------------------------------------------
    %   STEP III: Sample gamma from Bernoulli
    % -----------------------------------------------------------------------------------------
    ind_perm = randperm(m)';
    for kk = 1:m
        j = ind_perm(kk);
        if j <= p
        else            
        theta = diag(gamma)*Btdraw(:,1:M+1);
        theta_j_star = theta;
        theta_j_star_star = theta;
        theta_j_star(j,:) = Btdraw(j,1:M+1);
        theta_j_star_star(j,:) = 0;
        x_star = 0;
        x_star_star = 0;
        for i = 1:t
            xtemp1 = (y(:,i) - Z((i-1)*p+1:i*p,:)*theta_j_star(:,s(i)));
            xtemp2 = (y(:,i) - Z((i-1)*p+1:i*p,:)*theta_j_star_star(:,s(i)));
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
    %   STEP IV: Sample SIGMA from inverse-Wishart
    % -----------------------------------------------------------------------------------------        
    sse_2=zeros(p,p);
    for i = 1:t
        theta = Btdraw(:,s(i)).*gamma;
        sse_2 = sse_2 + (y(:,i) - Z((i-1)*p+1:i*p,:)*theta)*(y(:,i) - Z((i-1)*p+1:i*p,:)*theta)';
    end        
    % Draw SIGMA
    R_1 = inv(eta_inv + sse_2);
    R_2 = (a + t);
    rd = wish(R_1,R_2);
    sigma=inv(rd);
    
    % -----------------------------------------------------------------------------------------
    %   STEP I: Sample s using Chib (1998) algorithm
    % -----------------------------------------------------------------------------------------    
    BB = zeros(m/p,p,M+1);
    for i = 1:M+1
        BB(:,:,i) = reshape(Btdraw(:,i)',p,m/p)';
    end
    [pst,s,llikf] = drawstatesun(y,X,M,BB,sigma,P);
     
    % First get durations in each regime:
    dur = zeros(M+1,1);
    dur(1,1)=1;
    for i=1:M+1
        dur(i,1) = sum(s==i);
    end
    % restrict regimes with duration only 1 period
    s1=s;
    prev_dur = 0;
    for i = 1:M+1
        prev_dur = sum(dur(1:i-1));
        if dur(i,1)<=3
            if prev_dur+dur(i)<t
                s1(prev_dur+1:prev_dur+dur(i,1)) = s(prev_dur+dur(i,1)+1);
                s1(prev_dur+1:end) = s1(prev_dur+1:end)-1;
            else %we are in the last regime
                s1(prev_dur+1:prev_dur+dur(i,1)) = s(prev_dur);
            end
        end
    end
    s=s1;
    
    % -----------------------------------------------------------------------------------------
    %   STEP V: Sample P from Beta
    % -----------------------------------------------------------------------------------------     
    P = drawPun(y,X,M,s,aa,bb);
    
    %----------------------------SAVE AFTER-BURN-IN DRAWS AND IMPULSE RESPONSES -----------------
    if irep > nburn;
        Bt_postmean = Bt_postmean + Btdraw;
        gamma_draws(irep-nburn,:) = gamma;
        Qmean = Qmean + Qdraw;
        sigma_draws(irep-nburn,:,:) = sigma;        
        sdraws(irep-nburn,:) = s';
        Pdraws(irep-nburn,:,:) = P;
    end % END saving after burn-in results
    
    % Now do h-step ahead forecasting
    X_FORE = [y(:,t)' X(t,2:p*(plag-1)+1)];
    beta_fore = (reshape(gamma,p,m/p)'.*reshape(Btdraw(:,s(t)),p,m/p)')';
    miu = [beta_fore(:,1) ; zeros(p*(plag-1),1)];
    BETA_FORE = [beta_fore(:,2:end); eye(p*(plag-1)) zeros(p*(plag-1),p)];
    y_fore = zeros(nfore,p);
    VAR_MEAN = 0;
    for ii = 1:nfore
        VAR_MEAN =  VAR_MEAN + (BETA_FORE^(ii-1))*miu;   
        FORECASTS = VAR_MEAN + (BETA_FORE^ii)*X_FORE';   
        y_fore(ii,:) = FORECASTS(1:p,:)';
    end
    
    
    
end %END main Gibbs loop (for irep = 1:nrep+nburn)
clc;
toc; % Stop timer and print total time
%=============================GIBBS SAMPLER ENDS HERE==================================
Bt_postmean = Bt_postmean./nrep;
Qmean = Qmean./nrep;




