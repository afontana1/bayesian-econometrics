% KP_PPT.m model which does structural breaks using KP(2007) prior in
% conditional mean and variance, and PPT(2006) prior for the break process.
% -------------------------------------------------------------------------
% The model is:
%
%         y[t] = Z[t] beta[s[t]] + exp( sigma[s[t]] / 2) e[t]
%         beta[m] = beta[m-1] + u[t]
%         sigma[m] = sigma[m-1] + v[t]
% 
%  ...(add later)
% -------------------------------------------------------------------------

clear all;
clc;
tic;
RandStream.setDefaultStream(RandStream('mt19937ar','seed',sum(100*clock)));


for var_rep = 4:6
    
%===========================| USER INPUT |=================================
% Gibbs related preliminaries
nrep = 1200;           % Gibbs draws to keep
nburn = 800;          % Burn in phase
ntot = nrep + nburn;   % Total draws
it_print = 100;         % Print every "it_print"-th iteration

% Model specification
constant = 1;         % 0: no intercept; 1: intercept
lags = 2;             % Number of AR lags

M_init = 3;           % Number of MAXIMUM break points for 1st forecasting period
                      % Implies that there is a MAXIMUM M+1 regimes
forecasting = 1;      % 0: no forecasting; 1: forecasting
forecast_method = 0;  % 0: Iterated forecasts; 1: Direct forecasts
nfore = 8;           % Number of predictions steps ahead 
nforerep = 3;         % Nubmer of times to forecast at each MCMC iteration

% Define the last observation of the first sample used to start producing forecasts
% recursively
first_sample_ends = cellstr('1990.Q4');

% ===========================| LOAD DATA |=================================
% Load the US macro series
load bigydata.dat;
load bigyearlab.dat;
load tcode.dat;
load ynames.mat;
load vars21.mat;
load vars9.mat;
load vars3.mat;
%---------------
data = bigydata;
yearlab = bigyearlab;

index_variable = vars9(var_rep);
    
% Transform the series
if forecast_method == 0
    Yraw_full = data(:,index_variable);
    nn_fore = nfore;
elseif forecast_method == 1    
    Yraw_full = yfcsta(data(:,index_variable),tcode(index_variable),nfore);
    Yraw_full = Yraw_full(1:end-nfore);
    Yraw_4_lags = data(:,index_variable);
    nn_fore = nfore;
    nfore = 1;
end
% Create lags
[traw kjsd] = size(Yraw_full); % M is the dimensionality of Y
ylag = mlag2(Yraw_full,lags);  % This routine creates the lagged dep variables   
Ylag = ylag(lags+1:end,:);

% Create RHS variables, x
if forecast_method == 0
    ylag = mlag2(Yraw_full,lags);  % This routine creates the lagged dep variables
    Xs = [ones(traw-lags,1) ylag(lags+1:traw,:)];   
    k = lags + 1;
elseif forecast_method == 1       
    if lags>0
        ylag = Yraw_4_lags;
        if lags>1   
            ylag = [ylag mlag2(Yraw_4_lags,lags-1)];   
        end
    else
        ylag = [];
    end
    Xs = [ones(traw-lags,1) ylag(lags+1:traw,:)];
    k = lags + 1;
end

% Correct # of observations of y after taking lags
Yraw = Yraw_full(lags+1:end,:);
t = size(Yraw,2);

% Get of observations for first period to do forecasting
first_per = 0.4;
T_full = size(Yraw,1);
T_thres = round(first_per*T_full);

anumber = T_full-T_thres;
MSFE_full = zeros(anumber,nfore);
MAFE_full = zeros(anumber,nfore);
PL_full   = zeros(anumber,nfore);
M_used    = zeros(anumber,1);

for sample = T_thres:T_full
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )
    clear y X P V betas sigma2
    if sample == T_thres
        M = M_init;
    else
        M = M_opt + 1;
        if M_opt<=0
            M=1;
        end
    end
    
    
    %In-sample observations
    y = Yraw(1:sample,:);
    X = Xs(1:sample,:);
    T = size(y,1);
    
    if sample <= T_full-nfore
        Yraw_f = Yraw(sample+1:sample+nfore,:); %Out-of-sample observations
    else
        Yraw_f = [Yraw(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),1)];
    end
%===========================| PRELIMINARIES |==============================
% Get time series observations
t = size(y,1);

% Get OLS quantities
beta_hat = y'/X';
sigma_hat = (y-X*beta_hat')'*(y-X*beta_hat')./(t-k-1);

%===========================| PRIORS
% Transition matrix probabilities
% pii distr as a Beta(a,b)
a=1; b=1;

% For sigma state equation innovation precision, G(_eta1,1/_eta2)
eta1 = .5;
eta2 = .5;
eta = (eta2/eta1);  % Prior mean of eta (as initial value)

% Hyperparameters for beta state equation innovation, W(hyp_sdf,scalmat) 
hyp_sdf = (k+1);
scalmat = 40*eye(k);
V = 0.01*eye(k,k); % Initialize V, the state variance of betas

%===========================| STORAGE SPACE FOR POSTERIORS & STUFF
% Transition probability matrix
P(:,:)=0.5.*eye(M+1,M+1);
for i=1:M       
    P(i,i+1)=1-P(i,i); %#ok<SAGROW>
end

% Initialize betas, sigma2
betas = 0.3*ones(1,k*(M+1));  %repmat(beta_hat,1,M+1);
sigma2 = 0.1*ones(1,M+1);   %repmat(sigma_hat,1,M+1); 
sigma_old = sigma2;

nu1 = 0.01*ones(t,1);
nu = nu1;
Bdraw = ones(t,k);

betasdraws = zeros(nrep,k*(M+1));
sigma2draws = zeros(nrep,M+1);
Vdraws = zeros(nrep,k,k);
etadraws = zeros(nrep,1);
sdraws = zeros(nrep,t);
Pdraws = zeros(nrep,M+1,M+1);
y_foredraws = zeros(nrep*nforerep,nfore);
PLdraws = zeros(nrep*nforerep,nfore);
%==========================================================================
%==========================| GIBBS SAMPLER |===============================
for irep = 1:ntot    % GIBBS iterations start here
    % Print iterations
    if mod(irep,it_print) == 0
        disp(irep);toc;
    end

    %-----| STEP 1: DRAW STATES, S[T]
    [pst,s,llikf] = drawstatesun(y,X,M,betas,sigma2,P);   

    %-----| STEP 2: DRAW PARAMETERS, BETAS, SIGMA2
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
    
    % 2.i) Sample regression coefficients, betas---------------------------
    [Bdraw,vv,nu,vvv] = drawpars(y,X,nu1,nu,V,eta,t,k,M,s,dur);
    
    % 2.ii) Sample the state covariances V,eta-----------------------------
    schol2 = scalmat; %prior scale matrix for sigma
    sum3 = eta2;      %prior scale matrix for eta
    for i = 1:t-1
        schol2 = schol2 + vv((i-1)*k+1:i*k,:); %sse for theta state equation
        sum3 = sum3 + 0.5*vvv(i,:);             %sse for nu state equation
    end
    Vinv = inv(schol2);
    Vinvdraw = wish(Vinv,t+hyp_sdf);          %draw V^-1
    V = inv(Vinvdraw);
    eta = inv( gamrnd(eta1+.5*t,1/sum3) );      %draw eta
    if eta > 8
        eta = .1;
    end
    
    betas = zeros(1,(M+1)*k);
    betas(1,1:(M+1)*k)=reshape(Bdraw(1:M+1,:)',1,(M+1)*k);
        
    sigma2 = zeros(1,M+1);
    sigma2(1,1:M+1) = nu(1:M+1,:)';
    sigma2(sigma2<0.0001)=sigma_old(sigma2<0.0001);
    sigma_old = sigma2;
    
    % nu is the Tx1 vector of volatilities that will be used to condition
    % on when estimating the Bdraws
    nu1 = [];
    for i = 1:M+1
        nu1 = [nu1; repmat(sigma2(1,i),dur(i,1),1)]; %#ok<AGROW>
    end
    
    %-----| STEP 3: DRAW TRANSITION PROBABILITIES, P
    P = drawPun(y,X,M,s,a,b);   
    
    %================Save post burn-in draws
    if irep>nburn
        %save parameter draws
        betasdraws(irep-nburn,:)  = betas;
        sigma2draws(irep-nburn,:) = sigma2;
        etadraws(irep-nburn,:)    = eta;
        Vdraws(irep-nburn,:,:)    = V;        
        sdraws(irep-nburn,:)      = s';
        Pdraws(irep-nburn,:,:)    = P;
        
        %==========Forecasting
        if forecasting == 1
            y_fore = zeros(nforerep,nfore);
            PL = zeros(nforerep,nfore);
            for forep = 1:nforerep
                s_fore = [s ; zeros(nfore,1)];
                betas_fore = [betas(1,(s(t)-1)*k+1:s(t)*k) ; zeros(nfore,k)];
                sigma2_fore = [sigma2(1,s(t)); zeros(nfore,1)];
                for ii = 1:nfore
                    nii = sum(s_fore==s_fore(t+ii-1));
                    p_fore = betarnd(a+nii,b+1);    % Draw Pkk
                    % Draw S(T+h)
                    if p_fore > rand
                        s_fore(t+ii) = s_fore(t+ii-1);       
                    else
                        s_fore(t+ii) = s_fore(t+ii-1) + 1;
                    end
                    
                    % Update the parameters
                    if s_fore(t+ii) == s_fore(t+ii-1)
                        betas_fore(ii+1,:) = betas_fore(ii,:);
                        sigma2_fore(ii+1,:) = sigma2_fore(ii,:);
                    else
                        betas_fore(ii+1,:) = betas_fore(ii,:) + randn(1,k)*chol(V);
                        % We do not want to forecast with explosive
                        % parameter draws. Here I check only the AR(1)
                        % coefficient and if it is explosive I set it back
                        % to the previous regime (instead of drawing again
                        % until stationary which can be inefficient computationally)
                       if abs(betas_fore(ii+1,1*constant + 1)) >= 1.000                        
                          betas_fore(ii+1,1*constant + 1) = betas_fore(ii,1*constant + 1);
                       end
                        log_sigma_tplusone = log(sigma2_fore(ii,:)) + sqrt(eta)*randn;
                        sigma2_fore(ii+1,:) = exp(log_sigma_tplusone);
                    end
                end
                X_fore = [1 y(t,:) X(t,2:lags)];
                y_hat = X_fore*betas_fore(2,:)' + sqrt(sigma2_fore(2))*randn;
                y_fore(forep,1) = y_hat;
                for ii = 1:nfore-1  % Predict T+2, T+3 until T+h                             
                    if ii < lags 
                        X_fore = [1 y_hat X_fore(:,2:lags)];                             
                        % This gives the forecast T+i for i=1,..,p                             
                        y_hat = X_fore*betas_fore(ii+2,:)' + sqrt(sigma2_fore(ii+2))*randn;     
                        y_fore(forep,ii+1) = y_hat;
                    elseif  ii >= lags
                        X_fore = [];       
                        for indlag = 1:lags                  
                            X_fore =  [X_fore y_fore(forep,ii - indlag + 1)];        %#ok<AGROW>
                        end
                        X_fore = [1 X_fore]; %#ok<AGROW>
                        y_hat = X_fore*betas_fore(ii+2,:)' + sqrt(sigma2_fore(ii+2))*randn;
                        y_fore(forep,ii+1) = y_hat;
                    end
                end %  the last value of 'Y_temp' is the prediction T+h
                %PL(forep,:) = ksdensity(y_fore(forep,:),Yraw_f');                         
            end  % End forecasting nforerep times
            y_foredraws(((irep-nburn)-1)*nforerep+1:(irep-nburn)*nforerep,:) = y_fore;
            %PLdraws(((irep-nburn)-1)*nforerep+1:(irep-nburn)*nforerep,:) = PL;
        end  % End forecasting        
    end  % End saving after burn-in draws
    
    
end    %GIBBS iterations end here

% Find optimal number of breaks
sss = median(sdraws,1);
dur = zeros(M+1,1);
dur(1,1)=1;
for i=1:M+1
    dur(i,1) = sum(sss==i);
end

M_opt = numel(find(dur > 3))-1;

% Get posterior predictive median
med_forecast = median(y_foredraws,1);
% Now calculate the statistics of interest
MSFE_full(sample-T_thres+1,:) = (med_forecast - Yraw_f').^2;
MAFE_full(sample-T_thres+1,:) = abs(med_forecast - Yraw_f');
%PL_full(sample-T_thres+1,:)   = mean(PLdraws,1);
for i_I = 1:nfore
    PL_full(sample-T_thres+1,i_I)   =  ksdensity(y_foredraws(:,i_I),Yraw_f(i_I));
    PL_full2(sample-T_thres+1,i_I)   =  kernel_PL(Yraw_f(i_I),y_foredraws(:,i_I));
end
M_used(sample-T_thres+1,:) = M;
end %recursive forecasts

cd D:\MATLAB_CODE\DMA_TVP_VAR\competing\structural_breaks\Results;
model='KP_PPT';
save(sprintf('%s_%s_%g_%g.mat',model,cell2mat(ynames(index_variable)),lags,nn_fore),'-mat');
pause(3);
cd D:\MATLAB_CODE\DMA_TVP_VAR\competing\structural_breaks;
end