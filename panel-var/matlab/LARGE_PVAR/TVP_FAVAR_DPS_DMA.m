% TVP_VAR_DPS_DMA_sim.m - Forecasting with Large TVP-VAR using forgetting factors
% MULTIPLE MODEL CASE / DYNAMIC PRIOR SELECTION (DPS) AND DYNAMIC MODEL
% AVERAGING (DMA)
%-------------------------------------------------------------------------------
% The model is:
%
%	 y[t] = theta[t] x[t] + e[t]
%	 theta[t] = theta[t-1] + u[t]
%
% where x[t] = I x (y[t-1],...,y[t-p]) (Kronecker product), and e[t]~N(0,V[t])
% and u[t]~N(0,Q[t]).
%
% Additionally:
%
%  V[t] = kappa V[t-1] + (1-kappa) e[t-1]e[t-1]'
%  Q[t] = (1 - 1/lambda) S[t-1|t-1]
%
% This code estimates lambda and allows it to be time-varying. The specification is:
%
%  lambda[t] = lambda[min] + (1-lambda[min]) LL^(e[t]e[t]')
%
%-------------------------------------------------------------------------------
%  - This code allows to calculate ONLY iterated forecasts
%  - This code does predictive simulation by fixing theta[T+1],
%  theta[T+2],... from Normals with mean theta[T] (no drifting parameters
%  out-of-sample).
%  - This code does "online" forecasting, i.e. the Minnesota prior should not be
%  dependent on the data, so that the Kalman filter runs once for 1:T.
%-------------------------------------------------------------------------------
% Written by Dimitris Korobilis and Gary Koop
% University of Glasgow and University of Strathclyde
% This version: 15 January, 2012
%-------------------------------------------------------------------------------

clear all;
clc;

% Add path of data and functions
addpath('data');
addpath('functions');

%-------------------------------PRELIMINARIES--------------------------------------
% Choose grids for major tuning parameters
gamma  = [1e-10,1e-5,0.001,0.01,0.05,0.1,1,5];
lambda = [1];
kappa  = [0.99];

eta = 0.99;   % Forgetting factor for DPS (dynamic prior selection) and DMA

% Please choose:
p = 4;             % p is number of lags in the VAR part
N = 19;            % Number of cross-sections (countries)

prior = 1;        % 1: Use Koop-type Minnesota prior
                  % 2: Use Litterman-type Minnesota prior

% Number of factors to extract
nfac = 9;
                  
% Variables not to include in DMA
n_DMA = 3;      % Variables always included
varsN = 0 + 1;  % Additional variables in model averaging                 
                  
% Forecasting
nfore = 12;        % Forecast horizon (note: forecasts are iterated)
t0 = '2005M12';    % Set last observation of initial estimation period 
nsim = 500;      % Number of times to simulate from the predictive density

% Choose which results to print
% NOTE: CHOOSE ONLY 0/1 (FOR NO/YES) VALUES!
print_fore = 1;           % summary of forecasting results
print_coefficients = 0;   % plot volatilities and lambda_t (but not theta_t which is huge)
print_pred = 0;           % plot predictive likelihoods over time
print_Min = 0;            % print the Minnesota prior over time
%----------------------------------LOAD DATA----------------------------------------
% ========| LOAD DATA
load PVARdataEA.mat;
Y = Ynew;   % use first differences
Y = Y(2:end,:);
yearlab = yearlab(p+2:end);

T_thres = find(strcmp(yearlab,t0)==1);  % Convert t0 to numeric value

Y1 = cell(varsN,1);
M = zeros(varsN,1);
for ss = 1:varsN
    G = ss - 1 + n_DMA; 
    SS1 = [1:G];
    SS=[];    
    for i = 1:N
        GG = SS1 + 7*(i-1);   
        SS = [SS, GG]; 
    end 
    Y1{ss,1} = Y(:,SS);
    M(ss,1) = length(SS); % M is the dimensionality of Y
end
nos = varsN;

% The first nnn variables of each country are the variables of interest for forecasting
nnn = 1;
nfocus = N*nnn;

% ===================================| VAR EQUATION |==============================
% Generate lagged Y matrix. This will be part of the X matrix
x_t = cell(nos,1);
x_f = cell(nos,1);
y_t = cell(nos,1);
K = zeros(nos,1);
lam = cell(nos,1);
fac = cell(nos,1);
for ss=1:nos    
    [fac{ss,1}, ~] = extract(standardize(Y1{ss,1}(1:T_thres+p,:)),nfac);
    G=1;
%     G = ss - 1 + n_DMA;
%     for ii = 1:G
%         [fac{ss,1}(:,(ii-1)*nfac+1:ii*nfac), lam{ss,1}(:,(ii-1)*nfac+1:ii*nfac)] = extract(standardize(Y1{ss,1}(1:T_thres+p,ii:G:N*G)),nfac);
%     end
    ylag = mlag2(fac{ss,1},p); 
    ylag = ylag(p+1:end,:);
    [temp,kk] = create_RHS(ylag,G*nfac,p,T_thres+p);
    x_t{ss,1} = temp;
    K(ss,1) = kk;
    x_f{ss,1} = ylag;
%     Y1{ss,1} = Y1{ss,1}(p+1:end,:);
    y_t{ss,1} = fac{ss,1}(p+1:end,:);
end

yearlab = yearlab(p+1:end);
% Time series observations
t = size(Y1{1,1},1)-p;
   
%----------------------------PRELIMINARIES---------------------------------
%========= PRIORS:
% Set the alpha_bar and the set of gamma values
alpha_bar = 10;

% Create variable that indexes all possible models combining different
% values of gamma, lambda and kappa
index = [];
for i=1:length(gamma)
    for j=1:length(lambda)
        for k=1:length(kappa)
            index = [index; [gamma(i) lambda(j) kappa(k)]];
        end
    end
end
nom = size(index,1);  % This variable defines the number of DPS models

%-------- Now set prior means and variances (_prmean / _prvar)
theta_0_prmean = cell(nos,1);
theta_0_prvar = cell(nos,1);
for ss=1:nos
    if prior == 1            % 1) "No dependence" prior
        for i=1:nom
            [prior_mean,prior_var] = Minn_prior_KOOP(alpha_bar,index(i,1),nfac*G,p,K(ss));   
            theta_0_prmean{ss,1}(:,i) = prior_mean;
            theta_0_prvar{ss,1}(:,:,i) = prior_var;        
        end
        Sigma_0{ss,1} = diag(diag(cov(y_t{ss,1}(1:T_thres-p,:)))); %#ok<*SAGROW> % Initialize the measurement covariance matrix (Important!)
    elseif prior == 2        % 2) Full Minnesota prior
        for i=1:nom
            [prior_mean,prior_var,sigma_var] = Minn_prior_LITT(y_t{ss,1}(1:T_thres,:),x_f{ss,1}(1:T_thres,:),alpha_bar,index(i,1),M(ss),p,K(ss),T_thres);  
            theta_0_prmean{ss,1}(:,i) = prior_mean;
            theta_0_prvar{ss,1}(:,:,i) = prior_var;
        end
        Sigma_0{ss,1} = sigma_var; % Initialize the measurement covariance matrix (Important!)
    end
end

% Initialize matrices
theta_pred = cell(nos,1);   
theta_update = cell(nos,1);
R_t = cell(nos,1);
S_t = cell(nos,1);
y_t_pred = cell(nos,1);
e_t =cell(nos,1);
A_t = cell(nos,1);
n_t = cell(nos,1);
V_t = cell(nos,1);
SIGMA_t = cell(nos,1);
y_fore = cell(nos,1);
omega_update = cell(nos,1);
omega_predict = cell(nos,1);
ksi_update = zeros(t,nos);
ksi_predict = zeros(t,nos);
w_t = cell(nos,1);
w2_t = zeros(t,nos);
f_l = cell(nos,1);
max_prob_DMS = zeros(t,1);
index_best = zeros(t,1);
index_DMA = zeros(t,nos);

anumber = t-T_thres+1;
y_t_DMA = zeros(nfore,nfocus,anumber);
y_t_DMS = zeros(nfore,nfocus,anumber);
LOG_PL_DMA = zeros(anumber,nfore);
MSFE_DMA = zeros(anumber,nfocus,nfore);
MAFE_DMA = zeros(anumber,nfocus,nfore);
LOG_PL_DMS = zeros(anumber,nfore);
MSFE_DMS = zeros(anumber,nfocus,nfore);
MAFE_DMS = zeros(anumber,nfocus,nfore);
logpl_DMA = zeros(anumber,nfocus,nfore);
logpl_DMS = zeros(anumber,nfocus,nfore);
offset = 1e-9;  % just a constant for numerical stability

%----------------------------- END OF PRELIMINARIES ---------------------------

%======================= BEGIN KALMAN FILTER ESTIMATION =======================
tic;
for irep = 1:t
    if mod(irep,ceil(t./40)) == 0
        disp([num2str(100*(irep/t)) '% completed'])
        toc;
    end
    for ss = 1:nos  % LOOP FOR 1 TO NOS VAR MODELS OF DIFFERENT DIMENSIONS        
        G = ss - 1 + n_DMA;               
        focus_vars = [];
        for ii1 = 1:nnn
            focus_vars = [focus_vars ii1:G:N*G];
        end
        G=1;
        if irep>=T_thres
            clear fac lam L;
            [fac{ss,1}, ~ ] = extract(standardize(Y1{ss,1}(1:irep+p,:)),nfac);
            L{ss,1} = Y1{ss,1}(1:irep+p,:)'/[ones(irep+p,1) fac{ss,1}]';
%             for ii = 1:G
%                 [fac{ss,1}(:,(ii-1)*nfac+1:ii*nfac), lam{ss,1}(:,(ii-1)*nfac+1:ii*nfac)] = extract(standardize(Y1{ss,1}(1:irep+p,ii:G:N*G)),nfac);
%                 L{ss,1}((ii-1)*N+1:ii*N,(ii-1)*nfac+1:ii*nfac) = Y1{ss,1}(1:irep+p,ii:G:N*G)'/fac{ss,1}(:,(ii-1)*nfac+1:ii*nfac)';%lam{ss,1}(:,(ii-1)*nfac+1:ii*nfac);
%             end
%             err = Y1{ss,1}(1:irep+p,:) - fac{ss,1}*L{ss,1}';
%             L{ss,1} = [mean(err)', L{ss,1}];
            ylag = mlag2(fac{ss,1},p);
            ylag = ylag(p+1:end,:);
            [temp,kk] = create_RHS(ylag,G*nfac,p,irep+p);
            x_t{ss,1} = temp;
            K(ss,1) = kk;
            x_f{ss,1} = ylag;
            y_t{ss,1} = fac{ss,1}(p+1:end,:);
        end
        % Find sum of probabilities for DPS
        if irep>1
            sum_prob_omega(ss,1) = sum((omega_update{ss,1}(irep-1,:)).^eta);  % this is the sum of the nom model probabilities (all in the power of the forgetting factor 'eta')
        end
        for k=1:nom % LOOP FOR 1 TO NOM VAR MODELS WITH DIFFERENT DEGREE OF SHRINKAGE            
            % Predict   
            if irep==1
                theta_pred{ss,1}(:,irep,k) = theta_0_prmean{ss,1}(:,k);         
                R_t{ss,1}(:,:,k) = theta_0_prvar{ss,1}(:,:,k);           
                omega_predict{ss,1}(irep,k) = 1./nom;
            else                
                theta_pred{ss,1}(:,irep,k) = theta_update{ss,1}(:,irep-1,k);
                R_t{ss,1}(:,:,k) = (1./index(k,2))*S_t{ss,1}(:,:,k);
                omega_predict{ss,1}(irep,k) = ((omega_update{ss,1}(irep-1,k)).^eta + offset)./(sum_prob_omega(ss,1) + offset);
            end
            xx = x_t{ss,1}((irep-1)*G*nfac+1:irep*G*nfac,:);
            y_t_pred{ss,1}(:,irep,k) = xx*theta_pred{ss,1}(:,irep,k);  % this is one step ahead prediction
       
            % Prediction error
            e_t{ss,1}(:,irep,k) = y_t{ss,1}(irep,:)' - y_t_pred{ss,1}(:,irep,k);  % this is one step ahead prediction error
            
            
            % Update SIGMA[t], VAR covariance matrix
            e2_t = (e_t{ss,1}(:,irep,k)*e_t{ss,1}(:,irep,k)');

            % EWMA estimator
            if irep==1
                SIGMA_t{ss,1}(:,:,irep,k) = index(k,3)*Sigma_0{ss,1};   
            else
                SIGMA_t{ss,1}(:,:,irep,k) = index(k,3)*SIGMA_t{ss,1}(:,:,irep-1,k) + (1-index(k,3))*e2_t;
            end

            % update theta[t] and S[t]
            Rx = R_t{ss,1}(:,:,k)*xx';
            KV = squeeze(SIGMA_t{ss,1}(:,:,irep,k)) + xx*Rx;
            KG = Rx/KV;
            theta_update{ss,1}(:,irep,k) = theta_pred{ss,1}(:,irep,k) + (KG*e_t{ss,1}(:,irep,k)); %#ok<*MINV>
            S_t{ss,1}(:,:,k) = R_t{ss,1}(:,:,k) - KG*(xx*R_t{ss,1}(:,:,k));
      
            % Find predictive likelihood based on Kalman filter and update DPS weights     
            if irep==1
                variance = Sigma_0{ss,1} + xx*Rx;
            else
                variance = SIGMA_t{ss,1}(:,:,irep,k) + xx(:,:)*Rx(:,:);
            end
            if det(variance) < 1e-10
                variance = abs(diag(diag(variance)));       
            end
            ymean = y_t_pred{ss,1}(:,irep,k);        
            ytemp = y_t{ss,1}(irep,:)';
            f_l{ss,1}(k,1) = mvnpdfs(ytemp,ymean,variance);       
            w_t{ss,1}(irep,k) = omega_predict{ss,1}(irep,k)*f_l{ss,1}(k,1);
        
            % Individual model forecasts for DPS
            if irep>=T_thres
%                 chol_var_beta = chol(S_t{ss,1}(:,:,k))';
                chol_var_y = chol(SIGMA_t{ss,1}(:,:,irep,k));                
                bbtemp  = theta_update{ss,1}(G*nfac+1:K(ss),irep,k);% + chol_var_beta*randn(K(ss),1);
                splace = 0;
                biga=0;
                for ii = 1:p                        
                    for iii = 1:nfac*G           
                        biga(iii,(ii-1)*nfac*G+1:ii*nfac*G) = bbtemp(splace+1:splace+nfac*G,1)';
                        splace = splace + nfac*G;
                    end
                end                
                beta_fore = [theta_update{ss,1}(1:nfac*G,irep,k)' ; biga'];
   
                % Start predictive simulation
                for sim = 1:nsim
                    Y_hat = 0;
                    % Now create forecast for h=1
                    X_FORE = [1 y_t{ss,1}(irep,:) x_f{ss,1}(irep,1:G*nfac*(p-1))];
                    Y_hat = X_FORE*beta_fore + randn(1,G*nfac)*chol_var_y;
                    y_fore{ss,1}(1,:,k,sim) = [1 Y_hat]*L{ss,1}';
                    % Now do forecasts for h>1
                    for ii = 1:nfore-1
                        if ii <= p   % if h<=p (number of lags)    
                            X_new_temp = [1 Y_hat X_FORE(:,2:G*nfac*(p-ii)+1)];                    
                            Y_temp = X_new_temp*beta_fore + randn(1,G*nfac)*chol_var_y;                    
                            Y_hat = [Y_hat Y_temp];
                        else  % if h>p (number of lags) 
                            X_new_temp = [1 Y_hat(:,1:G*nfac*p)];
                            Y_temp = X_new_temp*beta_fore + randn(1,G*nfac)*chol_var_y;
                            Y_hat = [Y_hat Y_temp];
                        end
                        % This cell array saves the draws from all forecast
                        % horizons, from all model sizes.
                        y_fore{ss,1}(ii+1,:,k,sim) = [1 Y_temp]*L{ss,1}';
                    end
                end % End predictive simulation 
            end

        end % End cycling through nom models with different shrinkage factors
    
        % Calculate the DPS probabilities
        sum_w_t = sum(w_t{ss,1}(irep,:),2);
        for k_3 = 1:nom
            omega_update{ss,1}(irep,k_3) = (w_t{ss,1}(irep,k_3) + offset)./(sum_w_t + offset);  % this is Equation (19)
        end
        [max_prob{ss,1},k_max{ss,1}] = max(omega_update{ss,1}(irep,:));
        index_DMA(irep,ss) = k_max{ss,1};
        
        % Use predictive likelihood of best (DPS) model, and fight the weight for DMA     
        w2_t(irep,ss) = omega_predict{ss,1}(irep,k_max{ss,1})*f_l{ss,1}(k_max{ss,1},1);
        
        
        % Find "observed" out-of-sample data for MSFE and MAFE calculations
        if irep <= t-nfore
            Yraw_f{ss,1} = Y1{ss,1}(irep+2:irep+nfore+1,:,:); %Pseudo out-of-sample observations                
        else
            Yraw_f{ss,1} =[Y1{ss,1}(irep+2:t+1,:) ; NaN(nfore-(t-irep),M(ss))];
        end
    end

    % Calculate the DMA probabilities
    for k_3 = 1:nos
        ksi_update(irep,k_3) = (w2_t(irep,k_3) + offset)./(sum(w2_t(irep,:)) + offset);  % this is Equation (19)
    end
    
    % Find best model for DMS
    [max_prob_DMS(irep,:),ss_max] = max(ksi_update(irep,:));
    index_DMS(irep,1) = k_max{ss_max,1};
    
    % Now we cycled over NOM and NOS models, do DMA-over-DPS
    if irep>=T_thres
        % Now we have the predictions for each model & the associated model
        % probabilities
        for ii = 1:nfore
            weight_pred = 0*y_fore{ss,1}(ii,focus_vars,k_max{ss},:);
            mean_fore = cell(nos,1);
            cov_fore = cell(nos,1);
            PL = zeros(nos,1);
            pl = zeros(nos,nfocus);
            % DPS-DMA prediction
            for ss = 1:nos                
                G = ss - 1 + n_DMA;
                focus_vars=[];
                for ii1 = 1:nnn
                    focus_vars = [focus_vars ii1:G:N*G];
                end 
                temp_predict = y_fore{ss,1}(ii,focus_vars,k_max{ss,1},:).*ksi_update(irep,ss);
                weight_pred = weight_pred + temp_predict;
                mean_fore{ss,1} = mean(squeeze(y_fore{ss,1}(ii,focus_vars,k_max{ss,1},:)),2);
                cov_fore{ss,1} = cov(squeeze(y_fore{ss,1}(ii,focus_vars,k_max{ss,1},:))');
                PL(ss,1) = mvnpdfs(Yraw_f{ss}(ii,focus_vars)',mean_fore{ss,1},diag(diag(cov_fore{ss,1})));
                j_in = 0;
                for j=focus_vars
                    j_in = j_in + 1;
                    pl(ss,j_in) = mvnpdfs(Yraw_f{ss}(ii,j)',mean(squeeze(y_fore{ss,1}(ii,j,k_max{ss,1},:))),cov(squeeze(y_fore{ss,1}(ii,j,k_max{ss,1},:))') );
                end
                Minn_gamms{ss,1}(irep-T_thres+1,1) = index(k_max{ss,1},1);
                lamb{ss,1}(irep-T_thres+1,1) = index(k_max{ss,1},2);
                kap{ss,1}(irep-T_thres+1,1) = index(k_max{ss,1},3);
            end
            
            y_t_DMA(ii,:,irep-T_thres+1) = mean(weight_pred,4);
            variance_DMA = cov(squeeze(weight_pred)');
            
            y_t_DMS(ii,:,irep-T_thres+1) = mean(y_fore{ss,1}(ii,focus_vars,k_max{ss_max},:),4);
            variance_DMS = cov(squeeze(y_fore{ss,1}(ii,focus_vars,k_max{ss_max},:))');
            
            
            LOG_PL_DMS(irep-T_thres+1,ii) = log(mvnpdfs(Yraw_f{ss}(ii,focus_vars)',y_t_DMS(ii,:,irep-T_thres+1)',diag(diag(variance_DMS))) + offset);
            MAFE_DMS(irep-T_thres+1,:,ii) = abs(Yraw_f{ss}(ii,focus_vars) - squeeze(y_t_DMS(ii,:,irep-T_thres+1)));
            MSFE_DMS(irep-T_thres+1,:,ii) = (Yraw_f{ss}(ii,focus_vars) - squeeze(y_t_DMS(ii,:,irep-T_thres+1))).^2;
            
            
            LOG_PL_DMA(irep-T_thres+1,ii) = sum(log(PL + offset).*ksi_update(irep,:)');
            MAFE_DMA(irep-T_thres+1,:,ii) = abs(Yraw_f{ss}(ii,focus_vars) - squeeze(y_t_DMA(ii,:,irep-T_thres+1)));
            MSFE_DMA(irep-T_thres+1,:,ii) = (Yraw_f{ss}(ii,focus_vars) - squeeze(y_t_DMA(ii,:,irep-T_thres+1))).^2;
            
            MAFE_RW(irep-T_thres+1,:,ii) = abs(Yraw_f{ss}(ii,focus_vars));
            MSFE_RW(irep-T_thres+1,:,ii) = (Yraw_f{ss}(ii,focus_vars)).^2;
            
            j_in = 0;
            for j=focus_vars
                j_in = j_in + 1;
                logpl_DMA(irep-T_thres+1,j_in,ii) = sum(log(pl(:,j_in) + offset).*ksi_update(irep,:)');
                logpl_DMS(irep-T_thres+1,j_in,ii) = log(mvnpdfs(Yraw_f{ss}(ii,j)',y_t_DMS(ii,j_in,irep-T_thres+1)',variance_DMS(j_in,j_in)) + offset);
            end      
        end
    end
    
end
%======================== END KALMAN FILTER ESTIMATION ========================

%===================| PRINT RESULTS |=========================
clc;
toc;
format short g;
% summary of forecasting results
if print_fore == 1;
disp('==============| DMA RESULTS |==================')
disp('MSFE for the key variables of interest')
msfe_focus = mean(MSFE_DMA(1:end-1,:,1));
for iii = 2:nfore
    msfe_focus = [msfe_focus; mean(MSFE_DMA(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP       INFL      INTR']) %#ok<*NBRAK>
disp([(1:nfore)' msfe_focus])

disp('MAFE for the key variables of interest')
mafe_focus = mean(MAFE_DMA(1:end-1,:,1));
for iii = 2:nfore
    mafe_focus=[mafe_focus; mean(MAFE_DMA(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP       INFL      INTR'])
disp([(1:nfore)' mafe_focus])

disp('sum of log pred likes for the key variables of interest individually')
lpls_focus = sum(logpl_DMA(1:end-1,:,1));
for iii = 2:nfore
    lpls_focus = [lpls_focus; sum(logpl_DMA(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP      INFL      INTR'])
disp([(1:nfore)' lpls_focus])
disp('sum of log pred likes for the key variables of interest jointly')
lpl_focus = sum(LOG_PL_DMA(1:end-1,1));
for iii=2:nfore
    lpl_focus=[lpl_focus; sum(LOG_PL_DMA(1:end-iii,iii))];
end
disp(['    Horizon   TOTAL'])
disp([(1:nfore)' lpl_focus])
disp('                      ')
disp('                      ')

disp('==============| DMS RESULTS |==================')
disp('MSFE for the key variables of interest')
msfe_focus = mean(MSFE_DMS(1:end-1,:,1));
for iii = 2:nfore
    msfe_focus = [msfe_focus; mean(MSFE_DMS(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP       INFL      INTR'])
disp([(1:nfore)' msfe_focus])

disp('MAFE for the key variables of interest')
mafe_focus = mean(MAFE_DMS(1:end-1,:,1));
for iii = 2:nfore
    mafe_focus=[mafe_focus; mean(MAFE_DMS(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP       INFL      INTR'])
disp([(1:nfore)' mafe_focus])

disp('sum of log pred likes for the key variables of interest individually')
lpls_focus = sum(logpl_DMS(1:end-1,:,1));
for iii = 2:nfore
    lpls_focus = [lpls_focus; sum(logpl_DMS(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP      INFL      INTR'])
disp([(1:nfore)' lpls_focus])
disp('sum of log pred likes for the key variables of interest jointly')
lpl_focus = sum(LOG_PL_DMS(1:end-1,1));
for iii=2:nfore
    lpl_focus=[lpl_focus; sum(LOG_PL_DMS(1:end-iii,iii))];
end
disp(['    Horizon   TOTAL'])
disp([(1:nfore)' lpl_focus])
end


% plot volatilities and lambda_t (but not theta_t which is huge)
if print_coefficients == 1;
    prob_pl = omega_update{1,1}(index_DMA(:,1));
    for ss=2:nos
        prob_pl = [ prob_pl omega_update{ss,1}(index_DMA(:,ss))]; %#ok<*AGROW>
    end
    final_prob = 0*prob_pl;
    for sss = 1:nos
        final_prob(:,sss) = prob_pl(:,sss)./sum(prob_pl,2);
    end
    figure
    plot(yearlab,final_prob)
    warning off;
    legend('small VAR','medium VAR','large VAR')
    title('Time-varying probabilities of small/medium/large VARs')
end
% plot predictive likelihoods over time
if print_pred == 1;
    figure
    subplot(2,2,1)
    plot(yearlab(T_thres+1:end),cumsum(LOG_PL_DMS(1:end-1,1)))
    title('Cumulative sum of total predictive likelihood h=1')
    subplot(2,2,2)
    plot(yearlab(T_thres+2:end),cumsum(LOG_PL_DMS(1:end-2,2)))
    title('Cumulative sum of total predictive likelihood h=2')
    subplot(2,2,3)
    plot(yearlab(T_thres+3:end),cumsum(LOG_PL_DMS(1:end-3,3)))       
    title('Cumulative sum of total predictive likelihood h=3')
    subplot(2,2,4)
    plot(yearlab(T_thres+4:end),cumsum(LOG_PL_DMS(1:end-4,4)))    
    title('Cumulative sum of total predictive likelihood h=4')
end
% print the Minnesota prior over time
if print_Min == 1;
    disp('=========MINNESOTA PRIOR==========')
    disp('Best gammas for each time period')
    vars_Min = (T_thres:t)';
    for ss=1:nos
        vars_Min = [vars_Min  Minn_gamms{ss,1}];
    end
    lll={'period', 'smallVAR', 'mediumVAR', 'largeVAR'};
    disp(lll(1:nos+1));
    disp(vars_Min);
end

clear R_t S_t theta_pred theta_0_prvar x_t
save(sprintf('%s_%g_%g_%g_%g.mat','TVP_FAVAR_DPS_DMA',nfac,nom,lambda,kappa),'-mat');