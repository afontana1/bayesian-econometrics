% TVP-VAR Time varying structural VAR with constant covariance matrix
% ------------------------------------------------------------------------------------
% This code implements the Homoskedastic TVP-VAR using the Durbin and Koopman (2002)
% algorithm for state-space models.
% ************************************************************************************
% The model is:
%
%     Y(t) = B0(t) + B1(t)xY(t-1) + B2(t)xY(t-2) + u(t) 
% 
%  with u(t)~N(0,H).
% The state equation is
%
%            B(t) = B(t-1) + error
%
% where B(t) = [B0(t),B1(t),B2(t)]'.
%
% ************************************************************************************
%   NOTE: 
%      There are references to equations of Primiceri, "Time Varying Structural Vector
%      Autoregressions & Monetary Policy",(2005),Review of Economic Studies 72,821-852
%      for your convenience. The definition of vectors/matrices is also based on this
%      paper. 
%   VERSION:
%      This version: June 15, 2008
%   AUTHOR: 
%      Dimitris Korobilis
%      Department of Economics, University of Strathclyde
%
%   Enjoy! (...and extend/modify)
% ------------------------------------------------------------------------------------
clear all;
clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

% Add path of random number generators
addpath('functions')

%-----------------------------LOAD DATA------------------------------------
% Load Korobilis (2008) quarterly data
load ydata.dat;

Yraw = ydata;
%Yraw(:,1) = Yraw(:,1)*10;
%----------------------------PRELIMINARIES---------------------------------
% Set some Gibbs - related preliminaries
nsave = 30000;   % Number of draws to save
nburn = 20000;  % Number of draws to discard
ntot = nsave + nburn;  % Number of total draws
it_print = 100;  %Print in the screen every "it_print"-th iteration

% Number of observations and dimension of Y
[t p] = size(Yraw);
plag = 4; % plag is number of lags in the VAR part

nfore = 4; %forecasts ahead                      
numa = p*(p-1)/2;
% ===================================| VAR EQUATION |=========================
% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Yraw,plag); % Y is [T x m]. ylag is [T x (nk)]
% Form RHS matrix X_t = [1 y_t-1 y_t-2 ... y_t-k] for t=1:T
ylag = ylag(plag+1:t,:);

m = p + plag*(p^2); % m is the number of elements in the state vector
% Create X_t matrix as in Primiceri equation (4). Of course I have reserved
% "X" for the data I use to extract factors, hence name this matrix "Z".
x2 = zeros((t-plag)*p,m);
for i = 1:t-plag
    ztemp = eye(p);
    for j = 1:plag        
        xtemp = ylag(i,(j-1)*p+1:j*p);
        xtemp = kron(eye(p),xtemp);
        ztemp = [ztemp xtemp];  %#ok<AGROW>
    end
    x2((i-1)*p+1:i*p,:) = ztemp;
end

x1 = [ones(t-plag,1) ylag];

% Redefine VAR variables y
Yraw = Yraw(plag+1:t,:);
y1 = Yraw';

% Time series observations
t=size(y1,2);

T_thres = 72;
T_full = t;
anumber = T_full-T_thres+1;
MSFE_full = zeros(anumber,p,nfore);
MAFE_full = zeros(anumber,p,nfore);
BIAS_full = zeros(anumber,p,nfore);
PL_full = zeros(anumber,p);
DM_full = zeros(anumber,nsave,p,nfore);
y_foredraws = zeros(nsave,nfore,p);
PL_draws = zeros(nsave,p);

for sample = T_thres:T_full
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )

    if sample <= T_full-nfore
        Yraw_f = Yraw(sample+1:sample+nfore,:); %Out-of-sample observations
    else
        Yraw_f = [Yraw(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),p)];
    end

    y = y1(:,1:sample);
    X = x1(1:sample,:);
    Z = x2(1:sample*p,:);
    x3 = kron(eye(p),X);
    t=sample;
    
%========= PRIORS:
%Minnesota
% % 1. Minnesota Mean on VAR regression coefficients
% a = 2-sqrt(3);
% s = zeros(plag+1,1);
% for i=0:plag
%     s(i+1,:) = (1+a)*((-a)^i);
% end
% B0_MIN = [s(1)*ones(1,p) ; kron(s(2:plag+1),eye(p))]';
% B0_MIN = B0_MIN(:);

B0_MIN = [zeros(1,p); 1*eye(p); zeros((plag-1)*p,p);]';
B0_MIN = B0_MIN(:);   

pi_1 = 1;
pi_2 = 0.1;
pi_3 = 1;
    
% Now get residual variances of univariate p-lag autoregressions. Here
% we just run the AR(p) model on each equation, ignoring the constant
% and exogenous variables (if they have been specified for the original
% VAR model)
sigma_sq = zeros(p,1); % vector to store residual variances
beta_i = zeros(p*plag+1,p);
for i = 1:p
    % Create lags of dependent variable in i-th equation      
    Ylag_i = [ones(t,1) ylag(1:t,:)];
    % Dependent variable in i-th equation
    Y_i = y(i,:)';
    % OLS estimates of i-th equation
    beta_i(:,i) = inv(Ylag_i'*Ylag_i)*(Ylag_i'*Y_i);       
    sigma_sq(i,1) = (1./(t-p+1))*(Y_i - Ylag_i*beta_i(:,i))'*(Y_i - Ylag_i*beta_i(:,i));
end
beta_i = beta_i';
% Now define prior hyperparameters.
% Create an array of dimensions K x M, which will contain the K diagonal
% elements of the covariance matrix, in each of the M equations.
V_i = zeros(1+plag*p,p);
   
% index in each equation which are the own lags
ind_MIN = zeros(p,plag);   
for i=1:p
    ind_MIN(i,:) = 1+i:p:(1+plag*p);
end
ind_const = 1:p:m;
for i = 1:p  % for each i-th equation
    for j = 1:(1 + plag*p)   % for each j-th RHS variable
        if j==1
            V_i(j,i) = pi_3*sigma_sq(i,1); % variance on constant                
        elseif find(j==ind_MIN(i,:))>0
            V_i(j,i) = pi_1./(ceil((j-1)/p).^2); % variance on own lags           
        elseif j < 2 + plag*p 
            for kj=1:p
                if find(j==ind_MIN(kj,:))>0
                    ll = kj;                   
                end
            end
            V_i(j,i) = (pi_2*sigma_sq(i,1))./((ceil((j-1)/p).^2)*sigma_sq(ll,1));
        else
            V_i(j,i) = pi_3*sigma_sq(i,1); % variance on exogenous variables
        end        
    end
end

% Now D0_Min is a diagonal matrix with diagonal elements the V_i
V_i = V_i';
D0_MIN = diag(V_i(:));  % this is the prior variance of the vector a

%Use uninformative values
B_OLS = 0*B0_MIN;
VB_OLS = eye(m);

%-------- Now set prior means and variances (_prmean / _prvar)
% This is the Kalman filter initial condition for the time-varying
% parameters B(t)
% B_0 ~ N(B_OLS, 4Var(B_OLS))
B_0_prmean = B_OLS;
B_0_prvar = 9*VB_OLS;
inv_B_0_prvar = inv(B_0_prvar);

% Note that for IW distribution I keep the _prmean/_prvar notation...
% Q is the covariance of B(t)
% Q ~ IW(k2_Q*size(subsample)*Var(B_OLS),size(subsample))
Q_prmean = 0.00001*VB_OLS;
Q_prvar = 2*(m+1);

% gamma_j ~ Bernoulli(1,p_j), for j = 1,...,m
p_j = 0.5*ones(m,1);
gamma = ones(m,1);

% Sigma is the covariance of the VAR covariance, SIGMA
% Sigma ~ IW(I,p+1)
Sigma_prmean = eye(p);
Sigma_prvar = p+1;

%========= INITIALIZE MATRICES:
% Specify covariance matrices for measurement and state equations
consQ = 0.0001;
Qdraw = consQ*eye(m);
Qchol = sqrt(consQ)*eye(m);
Btdraw = zeros(m,t+1);
Btdrawc = zeros(m,t+1);
Sigmadraw = 0.1*eye(p);
Sigmainvdraw = inv(Sigmadraw);
Sigmachol = chol(Sigmadraw);

% Storage matrices for posteriors and stuff
Bt_postmean = zeros(m,t+1);
Qmean = zeros(m,m);
Sigmamean = zeros(p,p);
sigma_draws = zeros(nsave,p,p);
gamma_draws = zeros(nsave,m);
B0_draws = zeros(nsave,m);
%----------------------------- END OF PRELIMINARIES ---------------------------

%====================================== START SAMPLING ========================================
%==============================================================================================
tic; % This is just a timer
disp('Number of iterations');

for irep = 1:ntot    % GIBBS iterations starts here
    % Print iterations
    if mod(irep,it_print) == 0
        disp(irep);toc;
    end
    % -----------------------------------------------------------------------------------------
    %   STEP I: Sample B from p(B|y,A,Sigma,V) (Drawing coefficient states, pp. 844-845)
    % -----------------------------------------------------------------------------------------
    % Draw initial condition for B(t)
    vbar = zeros(m,m);
    xhy=zeros(m,1);
    yhat1 = y*0;
    for i = 1:t
        zhat1 = Z((i-1)*p+1:i*p,:)*diag(gamma);
        yhat1(:,i) = y(:,i) - zhat1*Btdrawc(:,i);
    end
    yhat2=yhat1';
    VARIANCE = kron(Sigmainvdraw,eye(t));
    x_star = (ones(t*p,1)*gamma').*x3;
    beta_var = inv(inv_B_0_prvar + x_star'*VARIANCE*x_star);
    beta_mean = beta_var*(inv_B_0_prvar*B_OLS + x_star'*VARIANCE*yhat2(:));
    beta = beta_mean + chol(beta_var)'*randn(m,1);
    beta1 = reshape(beta,m/p,p);
    beta2 = beta1';% Draw from the initial condition B(0) 
    B0draw = beta2(:);
    
    ya = zeros(p,t);
    for i = 1:t
        ya(:,i) = y(:,i) - Z((i-1)*p+1:i*p,:)*diag(gamma)*B0draw;
    end
    
    % Now get a draw of B(t) using the Durbin and Koopman (2002) smoother
    [Btdrawc,llikkeep] = dk(ya,p,m,t,Qchol,Sigmadraw,Qdraw,Z*diag(gamma));

    % Add on the initial condition B(0)
    for i = 1:t+1
        Btdraw(:,i) = Btdrawc(:,i) + B0draw;
    end
    
    % Now get the SSE in the state equation (to estimate the covariance Q)
    Btemp = Btdraw(:,2:t+1)' - Btdraw(:,1:t)';
    sse_2 = zeros(m,m);
    for i = 1:t
        sse_2 = sse_2 + Btemp(i,:)'*Btemp(i,:);
    end

    % Draw Q, the coavariance matrix of the time-varying parameters B(t)
    Qinv = inv(sse_2 + Q_prmean);
    Qinvdraw = wish(Qinv,t+Q_prvar);
    Qdraw = inv(Qinvdraw);      % Qdraw is a draw from the posterior of Q
    Qchol = chol(Qdraw);

    % -----------------------------------------------------------------------------------------
    %   STEP II: Sample gamma from Bernoulli
    % -----------------------------------------------------------------------------------------
    % It is preferable to draw each gamma(j) in random order
    ind_perm = randperm(m)';
    for kk = 1:m
        j = ind_perm(kk);
        if j == 1 || j == 2 || j == 3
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
            x_star = x_star + xtemp1'*Sigmainvdraw*xtemp1;
            x_star_star = x_star_star + xtemp2'*Sigmainvdraw*xtemp2; 
        end   
        c_j = p_j(j)*exp(-1/2*x_star);
        d_j = (1-p_j(j))*exp(-1/2*x_star_star);
        p_j_tilde = c_j / (c_j+d_j);
        gamma(j,1) = bernoullirnd(p_j_tilde);    
        end
    end    
    gamma_mat = reshape(gamma,p,m/p)';
    % -----------------------------------------------------------------------------------------
    %   STEP III: Sample Sigma from p(Sigma|y,B_t) which is i-Wishart
    % -----------------------------------------------------------------------------------------
    sse_2 = zeros(p,p);
    for i = 1:t
        theta = Btdraw(:,i).*gamma;
        sse_2 = sse_2 + (y(:,i) - Z((i-1)*p+1:i*p,:)*theta)*(y(:,i) - Z((i-1)*p+1:i*p,:)*theta)';
    end
    
    % Draw SIGMA, the VAR covariance matrix
    Sigmainv = inv(sse_2);
    Sigmainvdraw = wish(Sigmainv,t);
    Sigmadraw = inv(Sigmainvdraw);  % Sigmadraw is a draw from the posterior of SIGMA
    Sigmachol = chol(Sigmadraw);    
    
    %----------------------------SAVE AFTER-BURN-IN DRAWS AND IMPULSE RESPONSES -----------------
    if irep > nburn
        Bt_postmean = Bt_postmean + Btdraw;
        B0_draws(irep-nburn,:) = B0draw;
        gamma_draws(irep-nburn,:) = gamma;
        Qmean = Qmean + Qdraw;
        sigma_draws(irep-nburn,:,:) = Sigmadraw;
        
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
            PL_draws(irep-nburn,ii) = mvnpdf(Yraw_f(ii,:),y_fore(ii,:),Sigmadraw);
        end
        y_foredraws(irep-nburn,:,:) = y_fore;
    end % END saving after burn-in results
end %END main Gibbs loop (for irep = 1:nsave+nburn)

% Get posterior predictive median
med_forecast = squeeze(median(y_foredraws,1));
% Now calculate the statistics of interest
for i_I = 1:nfore
    DM_full(sample-T_thres+1,:,:,i_I) = (squeeze(y_foredraws(:,i_I,:)) - repmat(Yraw_f(i_I,:),nsave,1)).^2;
    BIAS_full(sample-T_thres+1,:,i_I) = (med_forecast(i_I,:) - Yraw_f(i_I,:));
    MSFE_full(sample-T_thres+1,:,i_I) = (med_forecast(i_I,:) - Yraw_f(i_I,:)).^2;
    MAFE_full(sample-T_thres+1,:,i_I) = abs(med_forecast(i_I,:) - Yraw_f(i_I,:));
    PL_full(sample-T_thres+1,i_I)   =  mean(PL_draws(:,i_I));
end

end
cd D:\MATLAB_CODE\VAR_variable_selection\Results;
model='KM_VAR_TVP_DK_R';
save(sprintf('%s_%g_%g.mat',model,plag,nfore),'-mat');
cd D:\MATLAB_CODE\VAR_variable_selection;


toc;

