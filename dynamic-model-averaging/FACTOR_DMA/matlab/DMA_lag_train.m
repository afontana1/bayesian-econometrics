%This is Dimitris program (original is in kk1 directory), modified for
%block factors
%now modify so that models defined by whether a block and its lags together
%are in or out
% Online prediction using DMA (based on Raftery et al .(2007))
%
% TVP-AR with forgetting and recurssive moment estimation of the
% measurement variance.
%
%        y[t] = theta[t] x z[t] + e1,        e1 ~ N(0,V_t)
%    theta[t] = theta[t-1]      + e2,        e2 ~ N(0,S_t)  
%
% where z[t] is the matrix of predictor variables and theta[t] the
% time-varying regression coefficient.
%
% Here first define matrix z[t] in line 77 with the maximum number of
% regressors. Then BMA is done over all possible models defined by the
% columns of z_t (i.e. if N regressors in z_t, then #_of_models = 2.^N - 1
% I use 2 lags (see variable 'plag') which gives an intercept, the AR(1)
% coefficient and the AR(2) coefficient. All possible models are 7 = 2^3 -1.
%
% Written on 20/11/2008
% Dimitris Korobilis,
% University of Strathclyde

clear all;
clc;

for ggg=1:1
    if ggg==1
        d=1;
    elseif ggg==2
        d=6;
    elseif ggg==3
        d=12;
    end

%-----------------------------LOAD DATA------------------------------------
% Load monthly UK data
load UKdata.mat;
load namesX.mat;
load yearlab.mat;
load prices.dat;
xraw=UKdata;

% Choose the dependent variable
% 68 is IOP
% 116 is CPI
Y = xraw(:,68);                                   %  <----------------***** GARY *****


% Now standardize and demean the data
xraw = xraw./repmat(std(xraw,1),size(xraw,1),1);

% Define end-of-sample period, after which the first forecast is generated.
% First date in the sample is 1990.M1
date = cellstr('1995.M12');                        %  <----------------***** GARY *****
t0 = find(strcmp(yearlab,date)==1);

% Define factor indices
ind_int    = [19 20 21 22 23 24 25 26 32 33 34 35 36 37 38 39 40 41];
ind_out    = [2 3 4 5 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84];
ind_price  = [6 30 31 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132];
ind_demand = [7 8 9 10 11 12 13 14 15 16 17 18 50 51 52 53 54 55 56 57 85 86 87 88 89 90 91 92 93 94 95 133 134 135];
ind_fin    = [27 28 29 42 43 44 45 46 47 48 49 96 136 137 138 139 140];
ind_house  = [58 59 60];
ind_money  = [61 62 63 64 65 66 67];
ind_labour = [97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115];
                          
% Now extract factors from observed data
fint    = extract(xraw(1:t0,ind_int),1);
fout    = extract(xraw(1:t0,ind_out),1);
fprice  = extract(xraw(1:t0,ind_price),1);
fdemand = extract(xraw(1:t0,ind_demand),1);
ffin    = extract(xraw(1:t0,ind_fin),1);
fhouse  = extract(xraw(1:t0,ind_house),1);
fmoney  = extract(xraw(1:t0,ind_money),1);
flabour = extract(xraw(1:t0,ind_labour),1);

% Define matrix of predictors
X = [fint fout fprice fdemand ffin fhouse fmoney flabour];

% Number of observations and dimension of X and Y
T = size(Y,1);

% Number of exogenous predictors
h = size(X,2);

% Number of lags:                                 %  <----------------***** GARY *****
plag = 2; % plag is number of lags of the endogenous variable
hlag = 1; % hlag is number of EXTRA lags of the exogenous variables
LAGS = max(plag,hlag);

% Define d-step ahead forecasts (i.e. forward variable Y d-periods ahead
% the predictor variables).
% choices:  d=1  / y[t+1] = b[t] x X[t] + e[t+1]
%           d=4  / y[t+4] = b[t] x X[t] + e[t+4]
%           ... and so on
%d = 6;                                              %  <----------------***** GARY *****
Y2 = Y(2:end-d+1,:);
X = X(1:end-d,:);
Y = Y(1+d:end,:);
T=T-d;
t0=t0-d;
% ===================================| Create lagged depended variable|=========================
% Generate lagged Y matrix.
ylag = mlag2(Y2,plag); % Y is [T x m]. ylag is [T x (m x plag)]
ylag = ylag(LAGS+1:T,:);

xlag = mlag2(X,hlag);
xlag = xlag(LAGS+1:t0,:);

m = 1 + plag +  h*(hlag+1); % m is the number of elements in the state vector
% Create X_t
z_t = [X(LAGS+1:t0,:) xlag];
Z_t = [ones(t0-LAGS,1) ylag(1:t0-LAGS,:)];

% Redefine FAVAR variables y
y_t = Y(LAGS+1:T,:);

% Time series observations
yearlab = yearlab(LAGS+d+1:T+d,:);
T=size(y_t,1);
t0=size(z_t,1);

% create vector with names of variables
namesARY = cell(plag,1);
for ii = 1:plag
    ff = 'ARY_1';
    fg = strrep(ff, '1', num2str(ii));
    namesARY{ii,1} =  fg;
end

namesARX = cell(h*(hlag+1),1);
for ii = 1:hlag+1
    for j = 1:h   
        namesARX{(ii-1)*h + j,1} = [namesX{j,1} '_' num2str(ii)];  %#ok<*USENS>
    end
end

test1=cell(1,1);
test1{1,1} = 'constant';
%Xnames = ['constant'; namesARY ; namesARX ]; %This vector contains the names of the variables in x_t
Xnames = [test1; namesARY ; namesARX ]; %This vector contains the names of the variables in x_t

% ======================| Form all possible model combinations |======================
% if z_t (the full model matrix of regressors) has N elements, all possible combinations 
% are (2^N - 1), i.e. 2^N minus the model with all predictors/constant excluded (y_t = error)
N = size(z_t,2)/(hlag+1);
comb = cell(N,1);
for nn = 1:N
    % 'comb' has N cells with all possible combinations for each N
    tgary = combntns(1:N,nn);
    tempgary=[];
    ttG=tgary;
    for ij=1:hlag   
        ttG = ttG + N;   
        tempgary = [tempgary ttG]; %#ok<*AGROW>
    end
    tgary2=[tgary tempgary];
    comb{nn,1} = tgary2;
end

K = 2.^N;
index_temp = cell(K,1);
dim = zeros(1,N+1);
for nn=1:N
    dim(:,nn+1) = size(comb{nn,1},1);
    for jj=1:size(comb{nn,1},1)
        % Take all possible combinations from variable 'comb' and sort them
        % in each row of 'index'. Index now has a vector in each K row that
        % indexes the variables to be used, i.e. for N==3:
        % index = {[1] ; [2] ; [3] ; [1 2] ; [1 3] ; [2 3] ; [1 2 3]}
        index_temp{jj + sum(dim(:,1:nn)),1} = comb{nn,1}(jj,:);
    end
end

x_t = cell(K,1);
for ll2 = 1:K %#ok<*BDSCI>
    % Now also add the variables in Z_t that are always included in each
    % model (i.e. no DMA for the variables defined in Z_t, as opposed to
    % the variables in z_t)
    x_t{ll2,1} = [Z_t z_t(:,index_temp{ll2,1}')];%x_t_temp{ll2,1}];
end
index_temp2=cell(K,1);
% Fix now the dimensions of the "index" variable to include the indexes for
% the variables that are not subject to DMA
for iii=1:K
    index_temp2{iii,1} = index_temp{iii,1} + plag + 1;
end

index = cell(K,1);
for iii=1:K
    index{iii,1} = [ [1 2:plag+1] index_temp2{iii,1}];
end

%----------------------------PRELIMINARIES---------------------------------

%========= PRIORS:
%-------- Now set prior means and variances (_prmean / _prvar)
% theta_0 ~ N(theta_OLS, Var(theta_OLS))

PRM = 0; % Prior mean of state variable                        <----------------***** GARY *****
PRV = 100; % Prior variance of state variable                  <----------------***** GARY *****

theta_OLS = cell(K,1);
theta_0_prmean = cell(K,1);
theta_0_prvar = cell(K,1);
for ll = 1:K
    theta_OLS{ll,1} = (y_t(1:t0,:)'/x_t{ll,1}(1:t0,:)')'; 
    theta_0_prmean{ll,1} = PRM*ones(size(x_t{ll,1},2),1);
    if sum(x_t{ll,1}(:,1)) == T               %if this condition is satisfied, we have a constant in the model
        s_02 = (theta_OLS{ll,1}(1,1)).^2 + var(y_t(1:T,:));
        if size(x_t{ll,1},2) == 1             %if this condition is satisfied, we have the model with ONLY the constant as RHS variable
            theta_0_prvar{ll,1} = PRV;   %0.1*diag(s_02./100);
        else
            theta_0_prvar{ll,1} =  PRV*eye(size(x_t{ll,1},2));    %0.1*diag([s_02./100; (var(y_t(1:T,:))./var(x_t{ll,1}(1:T,2:end)))']);
        end
    else
        theta_0_prvar{ll,1} =   PRV*eye(size(x_t{ll,1},2));       %0.1*diag((var(y_t(1:T,:))./var(x_t{ll,1}(1:T,:)))');
    end
end

% initial model probability for each individual model
prob_0_prmean = 1./K;              %                      <----------------***** GARY *****

% Define forgetting factor(s):
lamda = 0.99;                      %                      <----------------***** GARY *****
inv_lamda = 1./lamda;
alpha = 0.99;                      %                      <----------------***** GARY *****

% Initialize matrices
theta_pred = cell(K,1);
R_t = cell(K,1);
prob_pred = zeros(1,T,K);
y_t_pred = cell(K,1);
e_t = cell(K,1);
A_t = cell(K,1);
V_t = cell(K,1);
theta_update = cell(K,1);
S_t = cell(K,1);
w_t = cell(K,1);
prob_update = zeros(1,T,K);
theta_recOLS = cell(K,1);
y_t_OLS = cell(K,1);
y_t_DMA = zeros(T,1);
y_t_BEST = zeros(T,1);
log_PL = zeros(K,1);
log_PL_DMA = zeros(T,1);
log_PL_BEST = zeros(T,1);
MSFE_train = zeros(t0,6,6);
%----------------------------- END OF PRELIMINARIES ---------------------------
tic;
disp('You are running program DMA_full.m')
disp('       ')

% =============================Start now the big Kalman filter loop 
for irep = 1:T % for 1 to T time periods
    if mod(irep,ceil(T./5)) == 0
        disp([num2str(100*(irep/T)) '% completed'])
        toc;
    end
    
     if irep<=t0
%         % Extract new factors using the new observation
%         fint    = extract(xraw(1:(irep+LAGS+d),ind_int),1);
%         fout    = extract(xraw(1:(irep+LAGS+d),ind_out),1);
%         fprice  = extract(xraw(1:(irep+LAGS+d),ind_price),1);
%         fdemand = extract(xraw(1:(irep+LAGS+d),ind_demand),1);
%         ffin    = extract(xraw(1:(irep+LAGS+d),ind_fin),1);
%         fhouse  = extract(xraw(1:(irep+LAGS+d),ind_house),1);
%         fmoney  = extract(xraw(1:(irep+LAGS+d),ind_money),1);
%         flabour = extract(xraw(1:(irep+LAGS+d),ind_labour),1);
%        
%         % Define matrix of predictors
%         X = [fint fout fprice fdemand ffin fhouse fmoney flabour];
%         X = X(1:end-d,:);
%         % Create lags of exogenous variables X       
%         xlag = mlag2(X,hlag);
%         xlag = xlag(LAGS+1:irep+LAGS,:);
%         % Create X_t
%         z_t = [X(LAGS+1:irep+LAGS,:) xlag];
%         Z_t = [ones(irep,1) ylag(1:irep,:)];
%         
%         x_t = cell(K,1);
%         for ll2 = 1:K   
%             % Now also add the variables in Z_t that are always included in each   
%             % model (i.e. no DMA for the variables defined in Z_t, as opposed to
%             % the variables in z_t)   
%             x_t{ll2,1} = [Z_t z_t(:,index_temp{ll2,1}')];
%         end
%         
        for lamda = 0.9:0.02:1
            for alpha = 0.9:0.02:1
                if irep>1
                    sum_prob_a = sum((prob_update(:,irep-1,1:K)).^alpha,3);  % this is the sum of the K model probabilities (all in the power of the forgetting factor 'a')
                end
                R_t = cell(K,1);
                for k = 1:K  % for 1 to K competing models
                    % -----------------------Predict
                    if irep==1
                        theta_pred{k,1}(:,irep) = theta_0_prmean{k,1};  % predict theta[t], this is Eq. (3)
                        % R_t{k,1}(:,:,irep) = inv_lamda*theta_0_prvar{k,1};  % predict R[t], this is Eq. (5)
                        R_t{k,1} = inv_lamda*theta_0_prvar{k,1};
                        temp1 = ((prob_0_prmean).^alpha);
                        prob_pred(:,irep,k) = temp1./(K*temp1);     % predict model probability, this is Eq. (17)
                    else
                        theta_pred{k,1}(:,irep) = theta_update{k,1}(:,irep-1);    % predict theta[t], this is Eq. (3)
                        %R_t{k,1}(:,:,irep) = inv_lamda.*S_t{k,1}(:,:,irep-1);     % predict R[t], this is Eq. (5)
                        R_t{k,1} = inv_lamda.*S_t{k,1};
                        prob_pred(:,irep,k) = ((prob_update(:,irep-1,k)).^alpha)./sum_prob_a;   % predict model probability, this is Eq. (17)
                    end
                    
                    % Now implememnt individual-model predictions of the variable of interest
                    y_t_pred{k,1}(irep,:) = x_t{k,1}(irep,:)*theta_pred{k,1}(:,irep);   %one step ahead prediction        
                           
                    % -------------------------Update
                    e_t{k,1}(:,irep) = y_t(irep,:) - x_t{k,1}(irep,:)*theta_pred{k,1}(:,irep); % one-step ahead prediction error
        
                    % We will need some products of matrices several times, which is better to define them
                    % once here for computational efficiency
                    R_mat = R_t{k,1};
                    xRx = x_t{k,1}(irep,:)*R_mat*x_t{k,1}(irep,:)';                           
        
                    % Update V_t - measurement error covariance matrix, see Equation (10)
                    if irep==1
                        A_t{k,1}(:,irep) = (1/irep)*((e_t{k,1}(:,irep)).^2 - xRx);
                        if A_t{k,1}(:,irep)>0
                            V_t{k,1}(:,irep) = A_t{k,1}(:,irep);
                        else
                            V_t{k,1}(:,irep) = .1; %abs(A_t(:,irep));
                        end
                    else
                        A_t{k,1}(:,irep) = ((irep-1)/irep)*V_t{k,1}(:,irep-1) + (1/irep)*(e_t{k,1}(:,irep).^2 - xRx);
                        if A_t{k,1}(:,irep)>0
                            V_t{k,1}(:,irep) = A_t{k,1}(:,irep);
                        else
                            V_t{k,1}(:,irep) = V_t{k,1}(:,irep-1);           
                        end
                    end
                    
                    % Update theta[t] (regression coefficient) and its covariance matrix S[t] (state equation covariance)
                    inv_mat = inv(V_t{k,1}(:,irep) + xRx);
                    theta_update{k,1}(:,irep) = theta_pred{k,1}(:,irep) + R_mat*x_t{k,1}(irep,:)'*inv_mat*e_t{k,1}(:,irep);
                    %S_t{k,1}(:,:,irep) = R_mat - R_mat*x_t{k,1}(irep,:)'*inv_mat*x_t{k,1}(irep,:)*R_mat;
                    S_t{k,1} = R_mat - R_mat*x_t{k,1}(irep,:)'*inv_mat*x_t{k,1}(irep,:)*R_mat;
       
                    % Update model probability
                    variance = abs(V_t{k,1}(:,irep) + xRx);                    
                    meant = x_t{k,1}(irep,:)*theta_pred{k,1}(:,irep);
                    f_l = (1/sqrt(2*pi*variance))*exp(-.5*(((y_t(irep,:) - meant)^2)/variance)); %normpdf(y_t(irep,:),mean,variance);
                    w_t{k,1}(:,irep) = prob_pred(:,irep,k)*f_l;  % this is Equation (20)        

                    % Calculate log predictive likelihood for each model, but only at
                    % time t = irep (otherwise we will have serious memory issues)
                    log_PL(k,1) = log(f_l);          
                end % end cycling through all possible K models
    
                % First calculate the denominator of Equation (19) (the sum of the w's)
                sum_w_t = 0;
                for k_2=1:K
                    sum_w_t = sum_w_t + w_t{k_2,1}(:,irep);
                end
                % Then calculate the updated model probabilities
                for k_3 = 1:K
                    prob_update(:,irep,k_3) = w_t{k_3,1}(:,irep)./sum_w_t;  % this is Equation (19)
                end
                
                % Now we have the predictions for each model & the associated model probabilities: Do DMA prediction
                for k_4 = 1:K
                    temp_pred = y_t_pred{k_4,1}(irep,:)*prob_pred(:,irep,k_4);
                    if log_PL(k_4,1)==-Inf
                        log_PL(k_4,1)=0;
                    end
                    temp_logPL = log_PL(k_4,1)*prob_pred(:,irep,k_4);
                    y_t_DMA(irep,:) = y_t_DMA(irep,:) + temp_pred;
                    log_PL_DMA(irep,:) = log_PL_DMA(irep,:) + temp_logPL;
                end
                
                % Get log_PL_BEST here (cannot get it after the main loop is finished, like with y_t_BEST)
                [temp_max_prob temp_best_model] = max(prob_update(1,irep,:));
                log_PL_BEST(irep,:) = log_PL(temp_best_model,:);
                
                kk1=round(lamda*100-89);
                kk2=round(alpha*100-89);
                MSFE_train(irep,kk1,kk2) = (y_t_DMA(irep,:) - y_t(irep,:)).^2;
            end
        end
        
        if irep==t0
            resul = squeeze(sum(MSFE_train,1));
            stop;
        end        
    end            
    
    
    if irep>t0
        % Extract new factors using the new observation
        fint    = extract(xraw(1:(irep+LAGS+d),ind_int),1);
        fout    = extract(xraw(1:(irep+LAGS+d),ind_out),1);
        fprice  = extract(xraw(1:(irep+LAGS+d),ind_price),1);
        fdemand = extract(xraw(1:(irep+LAGS+d),ind_demand),1);
        ffin    = extract(xraw(1:(irep+LAGS+d),ind_fin),1);
        fhouse  = extract(xraw(1:(irep+LAGS+d),ind_house),1);
        fmoney  = extract(xraw(1:(irep+LAGS+d),ind_money),1);
        flabour = extract(xraw(1:(irep+LAGS+d),ind_labour),1);
       
        % Define matrix of predictors
        X = [fint fout fprice fdemand ffin fhouse fmoney flabour];
        X = X(1:end-d,:);
        % Create lags of exogenous variables X       
        xlag = mlag2(X,hlag);
        xlag = xlag(LAGS+1:irep+LAGS,:);
        % Create X_t
        z_t = [X(LAGS+1:irep+LAGS,:) xlag];
        Z_t = [ones(irep,1) ylag(1:irep,:)];
        
        x_t = cell(K,1);
        for ll2 = 1:K   
            % Now also add the variables in Z_t that are always included in each   
            % model (i.e. no DMA for the variables defined in Z_t, as opposed to
            % the variables in z_t)   
            x_t{ll2,1} = [Z_t z_t(:,index_temp{ll2,1}')];
        end                              
    end            
    
    if irep>1
        sum_prob_a = sum((prob_update(:,irep-1,1:K)).^alpha,3);  % this is the sum of the K model probabilities (all in the power of the forgetting factor 'a')
    end
    R_t = cell(K,1);
    for k = 1:K  % for 1 to K competing models
        
        % -----------------------Predict
        if irep==1
            theta_pred{k,1}(:,irep) = theta_0_prmean{k,1};  % predict theta[t], this is Eq. (3)
          % R_t{k,1}(:,:,irep) = inv_lamda*theta_0_prvar{k,1};  % predict R[t], this is Eq. (5)
            R_t{k,1} = inv_lamda*theta_0_prvar{k,1};
            temp1 = ((prob_0_prmean).^alpha);
            prob_pred(:,irep,k) = temp1./(K*temp1);     % predict model probability, this is Eq. (17)
        else
            theta_pred{k,1}(:,irep) = theta_update{k,1}(:,irep-1);    % predict theta[t], this is Eq. (3)
            %R_t{k,1}(:,:,irep) = inv_lamda.*S_t{k,1}(:,:,irep-1);     % predict R[t], this is Eq. (5)
            R_t{k,1} = inv_lamda.*S_t{k,1};
            prob_pred(:,irep,k) = ((prob_update(:,irep-1,k)).^alpha)./sum_prob_a;   % predict model probability, this is Eq. (17)
        end

        % Now implememnt individual-model predictions of the variable of interest
        y_t_pred{k,1}(irep,:) = x_t{k,1}(irep,:)*theta_pred{k,1}(:,irep);   %one step ahead prediction        
        
        % -------------------------Update
        e_t{k,1}(:,irep) = y_t(irep,:) - x_t{k,1}(irep,:)*theta_pred{k,1}(:,irep); % one-step ahead prediction error
        
        % We will need some products of matrices several times, which is better to define them
        % once here for computational efficiency
        R_mat = R_t{k,1};
        xRx = x_t{k,1}(irep,:)*R_mat*x_t{k,1}(irep,:)';
        
        
        % Update V_t - measurement error covariance matrix, see Equation (10)
        if irep==1
            A_t{k,1}(:,irep) = (1/irep)*((e_t{k,1}(:,irep)).^2 - xRx);
            if A_t{k,1}(:,irep)>0
                V_t{k,1}(:,irep) = A_t{k,1}(:,irep);
            else
                V_t{k,1}(:,irep) = 1; %abs(A_t(:,irep));
            end
        else
            A_t{k,1}(:,irep) = ((irep-1)/irep)*V_t{k,1}(:,irep-1) + (1/irep)*(e_t{k,1}(:,irep).^2 - xRx);
            if A_t{k,1}(:,irep)>0
                V_t{k,1}(:,irep) = A_t{k,1}(:,irep);
            else
                V_t{k,1}(:,irep) = V_t{k,1}(:,irep-1);
            end
        end
        
        % Update theta[t] (regression coefficient) and its covariance matrix S[t] (state equation covariance)
        inv_mat = inv(V_t{k,1}(:,irep) + xRx);
        theta_update{k,1}(:,irep) = theta_pred{k,1}(:,irep) + R_mat*x_t{k,1}(irep,:)'*inv_mat*e_t{k,1}(:,irep);
        %S_t{k,1}(:,:,irep) = R_mat - R_mat*x_t{k,1}(irep,:)'*inv_mat*x_t{k,1}(irep,:)*R_mat;
        S_t{k,1} = R_mat - R_mat*x_t{k,1}(irep,:)'*inv_mat*x_t{k,1}(irep,:)*R_mat;
        
        % Update model probability
        variance = abs(V_t{k,1}(:,irep) + xRx);
        meant = x_t{k,1}(irep,:)*theta_pred{k,1}(:,irep);
        f_l = (1/sqrt(2*pi*variance))*exp(-.5*(((y_t(irep,:) - meant)^2)/variance)); %normpdf(y_t(irep,:),mean,variance);
        w_t{k,1}(:,irep) = prob_pred(:,irep,k)*f_l;  % this is Equation (20)
        
        % Calculate log predictive likelihood for each model, but only at
        % time t = irep (otherwise we will have serious memory issues)
        log_PL(k,1) = log(f_l);
        
    end % end cycling through all possible K models
    
    % First calculate the denominator of Equation (19) (the sum of the w's)
    sum_w_t = 0;
    for k_2=1:K
        sum_w_t = sum_w_t + w_t{k_2,1}(:,irep);
    end
    
    % Then calculate the updated model probabilities
    for k_3 = 1:K
        prob_update(:,irep,k_3) = w_t{k_3,1}(:,irep)./sum_w_t;  % this is Equation (19)
    end
    
    % Now we have the predictions for each model & the associated model probabilities: Do DMA prediction
    for k_4 = 1:K
        temp_pred = y_t_pred{k_4,1}(irep,:)*prob_update(:,irep,k_4);
        if log_PL(k_4,1)==-Inf
            log_PL(k_4,1)=0;
        end        
        temp_logPL = log_PL(k_4,1)*prob_update(:,irep,k_4);
        y_t_DMA(irep,:) = y_t_DMA(irep,:) + temp_pred;
        log_PL_DMA(irep,:) = log_PL_DMA(irep,:) + temp_logPL;
    end
    
    % Get log_PL_BEST here (cannot get it after the main loop is finished, like with y_t_BEST)
    [temp_max_prob temp_best_model] = max(prob_update(1,irep,:));
    log_PL_BEST(irep,:) = log_PL(temp_best_model,:);
end
%***********************************************************

% Find now the best models 
g = zeros(K,T);
for iii=1:K
    g(iii,:)= prob_update(1,:,iii) ;
end

for ii=1:T
    [max_prob(ii,1) best_model(ii,1)]=max(g(:,ii)); %#ok<AGROW>
end

for ii=1:T
    y_t_BEST(ii,1) = y_t_pred{best_model(ii,1),1}(ii,:);
end

% Print some directions for Gary to know which variable is which
clc;
disp('End of estimation')
toc;
disp('  ')
disp('If you want to plot the probs, use the command: plot(yearlab,prob_update{K,1}(1,:))')
disp('If you want to plot the regression coefficients, use the command: CHECK END OF THE CODE....')
disp('where "K" is the model number (1 to 2047, if you are using 11 predictors!)')
disp('Please check which variables are used in each model K using the command: Xnames(index{K,1})')
disp('For a specific choice of K, this gives the names of the variables of z_t included in the exogenous regressors.')
disp('  ')
disp('DMA predictions are in the vector "y_t_DMA"')
disp('Best model predictions (i.e. best at each time "t", not overall) are in the vector "y_t_BEST"')
disp('These are directly comparable with the actual observations vector "y_t"') 
disp('Hence: abs(y_t - y_t_DMA) , gives the mean absolute deviation')
disp('  ')
disp('Maximum probability of a single model at each point in time is in the vector "max_prob"')
disp('The index of the best single model at each point in time is in the vector "best_model"')
disp('Hence you may want to plot the "probabilities" and "theta" parameters for the "Ks" in the vector "best_model"')
disp('instead of using an arbitrary value for K. Also the command plot(yearlab,best_model) will give you an idea of how the')
disp('probabilities move at each point in time and which is the best model for each "t"')
disp('  ')
disp('Have fun')


disp('    ');disp('    ');disp('    ')
disp('             y ,       y_dma ,      y_best');
gg1=[y_t y_t_DMA y_t_BEST];
disp(gg1);
nst=t0;

% ------------------------| Compute forecast statistics |----------------------------
MSFE_DMA = (y_t - y_t_DMA).^2;
MSFE_BEST = (y_t - y_t_BEST).^2;
MAFE_DMA = abs(y_t - y_t_DMA);
MAFE_BEST = abs(y_t - y_t_BEST);

% print results
disp('    ')
disp('----------------------------------------------------------')
disp(['Forecasting performance, h=' num2str(d)])
disp('----------------------------------------------------------')
disp('    ')
disp('RESULTS FOR DMA')
disp('Sum of log(PL),   Sum of MSFE,  Sum of MAFE')
disp([sum(log_PL_DMA(nst+1:end)) sum(MSFE_DMA(nst+1:end)) sum(MAFE_DMA(nst+1:end))])
disp('   ')
disp('RESULTS FOR DMS')
disp('Sum of log(PL),   Sum of MSFE,  Sum of MAFE')
disp([sum(log_PL_BEST(nst+1:end)) sum(MSFE_BEST(nst+1:end)) sum(MAFE_BEST(nst+1:end))])
disp('----------------------------------------------------------')

disp('     ')
disp('date bestmodel maxprob');
gg2=cell(T,3);
for jj=1:T
   gg2{jj,1}=yearlab{jj};
   gg2{jj,2}=best_model(jj);
   gg2{jj,3}=max_prob(jj);
end
gg2a = gg2(nst+1:T,:);
disp(gg2a);

pfact=zeros(T,N);
for i=1:K   
    imod=index{i,1};  
    imods=size(imod,2);
    for j=1:T
        pgary=prob_update(1,j,i);
        for ii=1:imods-plag-1
            for jj=1:N
                if imod(1,plag+1+ii)==jj+plag+1       
                    pfact(j,jj)=pfact(j,jj) + pgary;           
                end
            end
        end        
    end
end

disp('number of coefficients in the best model');
for i=1:T
    gg4(i,1) = size(index{best_model(i,1)},2);
    gg5(i,1) = 0.5*(gg4(i,1)-(plag+1));
end
disp(gg5)

%-------------------------------------| PLOTS |----------------------------------------
% Plot the THETA coefficients, naming each line the way you asked

% PLEASE CHOOSE THE MODEL NUMBER YOU WANT TO PLOT:
%MODEL_NO = K;
% NOW YOU DO NOT HAVE TO DO ANYTHING ELSE, JUST RUN THIS CODE IN THE
% COMMAND WINDOW
%theta_plotted = theta_update{MODEL_NO,1}';
% Create figure
%figure1 = figure('PaperSize',[20 30],'Color',[1 1 0]);
%axes1 = axes('Parent',figure1,'YGrid','on','XGrid','on');
%hold all;
%for ii=1:size(theta_plotted,2)
%    hh ='\theta_1';
%    hg = strrep(hh, '1', num2str(ii));
%    plot(yearlab,theta_plotted(:,ii),'Parent',axes1,'LineWidth',2,'DisplayName',hg)
%end
%title({'\theta parameters for the full model'},'FontSize',14);
%legend1 = legend(axes1,'show');
%set(legend1,'Orientation','horizontal','FontSize',14);
%hold off;

% %----Plots probability graphs
ticks=0:20:T-nst;
ticklabels=yearlab(ticks+nst);
ticklabels{1}='';
figure((ggg-1)*3+1)
plot(gg5(nst+1:T,1))
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)
%title('Number of Factor Blocks in Best Model (Inflation)')
figure((ggg-1)*3+2)
subplot(2,1,1)
plot([1:T-nst],pfact(nst+1:T,1),'-',[1:T-nst],pfact(nst+1:T,2),'--',[1:T-nst],pfact(nst+1:T,3),'-.',[1:T-nst],pfact(nst+1:T,4),':')
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)
legend('International','Output','Price','Demand','Location', 'NorthWest')
%title('Total Probability of Models Which Contain Each Factor Block (Inflation)')
subplot(2,1,2)
plot([1:T-nst],pfact(nst+1:T,5),'-',[1:T-nst],pfact(nst+1:T,6),'--',[1:T-nst],pfact(nst+1:T,7),'-.',[1:T-nst],pfact(nst+1:T,8),':')
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)
legend('Finance','House','Money','Labour','Location','NorthWest')
%title('Total Probability of Models Which Contain Each Factor Block (Inflation)')

figure((ggg-1)*3+3)
pSize = zeros(K,1);
eSize = zeros(T,1);
for ii=1:T
    for kk=1:K
        fg=size(index{kk},2);
        gf=(fg-3)./2 + 3;    
        pSize(kk,:) = prob_update(:,ii,kk)*gf;
    end
    eSize(ii,:) = sum(pSize,1);
end
plot([1:T-nst],(eSize(nst+1:T)-3))
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)

end