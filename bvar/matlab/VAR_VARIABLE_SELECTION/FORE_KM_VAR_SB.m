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

Yraw = ydata;
%----------------------------PRELIMINARIES---------------------------------
% Set some Gibbs - related preliminaries
nsave = 30000;   % Number of draws to save
nburn = 20000;  % Number of draws to discard
ntot = nsave + nburn;  % Number of total draws
it_print = 100;  %Print in the screen every "it_print"-th iteration

% Number of observations and dimension of Y
[t p] = size(Yraw);
plag = 4; % plag is number of lags in the VAR part
M = 2;                % Number of MAXIMUM break points
                      % Implies that there is a MAXIMUM M+1 regimes                     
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
    t=sample;

    %========= PRIORS:
    %Minnesota
    B0_MIN = [zeros(1,p); 1*eye(p); zeros((plag-1)*p,p);]';
    B0_MIN = B0_MIN(:);   

    pi_1 = 1;
    pi_2 = .1;
    pi_3 = 10^2;
    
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
                V_i(j,i) = pi_1./(ceil((j-1)/p)); % variance on own lags           
            elseif j < 2 + plag*p 
                for kj=1:p
                    if find(j==ind_MIN(kj,:))>0
                        ll = kj;                   
                    end
                end
                V_i(j,i) = (pi_2*sigma_sq(i,1))./((ceil((j-1)/p))*sigma_sq(ll,1));
            else
                V_i(j,i) = pi_3*sigma_sq(i,1); % variance on exogenous variables
            end
        end
    end
    
    % Now D0_Min is a diagonal matrix with diagonal elements the V_i
    V_i = V_i';
    D0_MIN = diag(V_i(:));  % this is the prior variance of the vector a
    %-------- Now set prior means and variances (_prmean / _prvar)
    % B_0 ~ N(B_OLS, 4Var(B_OLS))
    B_0_prmean = B0_MIN(:);
    B_0_prvar = 4*eye(m);

    % Note that for IW distribution I keep the _prmean/_prvar notation,
    % but these are scale and shape parameters...
    % Q ~ IW(k2_Q*size(subsample)*Var(B_OLS),size(subsample))
    Q_prmean = (0.001)*(1 + m)*D0_MIN;
    Q_prvar = 1 + m;
    
    % Transition matrix probabilities
    % pii distr as a Beta(a,b)
    aa=8; bb=.1;                      %4. Few breaks prior
    
    % gamma_j ~ Bernoulli(1,p_j), for j = 1,...,m
    p_j = 0.8*ones(m,1);
    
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
    gamma_draws = zeros(nsave,m);
    sigma_draws = zeros(nsave,p,p);
    sdraws = zeros(nsave,t);
    Pdraws = zeros(nsave,M+1,M+1);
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
        %   STEP I: Sample B using Carter and Kohn (1994)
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
        %   STEP II: Sample gamma from Bernoulli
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
        %   STEP III: Sample SIGMA from inverse-Wishart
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
        %   STEP IV: Sample s using Chib (1998) algorithm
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
       
            % Now do h-step ahead forecasting
            X_FORE = [y(:,t)' X(t,2:p*(plag-1)+1)];
            beta_fore = (reshape(gamma,p,m/p)'.*reshape(Btdraw(:,s(t)),p,m/p)')';
            miu = [beta_fore(:,1) ; zeros(p*(plag-1),1)];      
            BB=beta_fore(:,2:end);
            BB2=0*BB';
            for i=1:plag
                BB2((i-1)*p+1:i*p,:) = BB(:,(i-1)*p+1:i*p);
            end
            BETA_FORE = [BB2'; eye(p*(plag-1)) zeros(p*(plag-1),p)];       
            y_fore = zeros(nfore,p);
            VAR_MEAN = 0;
            for ii = 1:nfore           
                VAR_MEAN =  VAR_MEAN + (BETA_FORE^(ii-1))*miu;          
                FORECASTS = VAR_MEAN + (BETA_FORE^ii)*X_FORE';          
                y_fore(ii,:) = FORECASTS(1:p,:)';
                PL_draws(irep-nburn,ii) = mvnpdf(Yraw_f(ii,:),y_fore(ii,:),sigma);
            end
            y_foredraws(irep-nburn,:,:) = y_fore;
        end % END saving after burn-in results
    end %END main Gibbs loop (for irep = 1:nrep+nburn)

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
% cd D:\MATLAB_CODE\VAR_variable_selection\Results;
model='KM_VAR_KP';
save(sprintf('%s_%g_%g.mat',model,plag,nfore),'-mat');
% cd D:\MATLAB_CODE\VAR_variable_selection;


toc;




