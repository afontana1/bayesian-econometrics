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
sigma_CC  = [.0001:.0002:.0009, .001:.002:.009, .01:.02:.09, .1:.2:.9, 1:2:9]';
lambda = [1];
kappa  = [0.99];
KSI_option = [1];%2];

eta = 0.99;   % Forgetting factor for DPS (dynamic prior selection) and DMA

% Please choose:
p = 1;             % p is number of lags in the VAR part
N = 19;            % Number of cross-sections (countries)

% Variables not to include in DMA
n_DMA = 3;      % Variables always included
varsN = 0 + 1;  % Additional variables in model averaging

% Forecasting
nfore = 12;        % Forecast horizon (note: forecasts are iterated)
t0 = '2005M12';    % Set last observation of initial estimation period 
nsim = 500;        % Number of times to simulate from the predictive density
fore_type = 1;     % 1: Predictive simulation; 2: Monte Carlo Integration 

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
yearlab = yearlab(2:end);

T_thres = find(strcmp(yearlab,t0)==1);  % Convert t0 to numeric value

Y1 = cell(varsN,1);
M = zeros(varsN,1);
for ss = 1:varsN
    G = ss-1 + n_DMA;    % Number of macro fundamentals + the exchange rate
    SS1 = [1:G];
    SS=[];    
    for i = 1:N
        GG = SS1+7*(i-1);   
        SS = [SS, GG]; 
    end
    Y1{ss,1} = Y(:,SS);
    M(ss,1) = length(SS); % M is the dimensionality of Y
end
t = size(Y1{1,1},1);

% The first nnn variables of each country are the variables of interest for forecasting
nnn = 1;
nfocus = N*nnn;

% Create variable that indexes all possible models combining different
% number of predictors, and different KSIs
index_M = [];
for i=1:varsN
    for j=1:length(KSI_option)
        index_M = [index_M; [i KSI_option(j)]];
    end
end
nos = size(index_M,1); % This variable defines the number of DMA/DMS models

% Create variable that indexes all possible models combining different
% values of sigma_CC, lambda and kappa
index = [];
for i=1:length(sigma_CC)
    for j=1:length(lambda)
        for k=1:length(kappa)
            index = [index; [sigma_CC(i) lambda(j) kappa(k)]];
        end
    end
end
nom = size(index,1);  % This variable defines the number of DPS models

% ===================================| VAR EQUATION |==============================
% Generate lagged Y matrix. This will be part of the X matrix
x_t = cell(varsN,1);
x_f = cell(varsN,1);
y_t = cell(varsN,1);
K = zeros(varsN,1);
for ss=1:varsN
    ylag = mlag2(Y1{ss,1},p); 
    ylag = ylag(p+1:end,:);
    [temp,kk] = create_RHS(ylag,M(ss),p,t);
    x_t{ss,1} = temp;
    K(ss,1) = kk;
    x_f{ss,1} = ylag;
    y_t{ss,1} = Y1{ss,1}(p+1:end,:);
end
yearlab = yearlab(p+1:end);
% Time series observations
t=size(y_t{1,1},1); %#ok<*NASGU>
   
%----------------------------PRELIMINARIES---------------------------------
%========= PRIORS:
SIGMA_0 = cell(nos,1);
for ss = 1:nos
    SIGMA_0{ss,1} = 1*eye(M(index_M(ss,1)));%(.1*diag(var(y_t{ss})));
end

% Initialize matrices
theta_pred = cell(nos,1);   
theta_update = cell(nos,1);
R_t = cell(nos,1);
S_t = cell(nos,1);
y_t_pred = cell(varsN,1);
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
f_l = cell(nom,1);
max_prob_DMS = zeros(t,1);
index_best = zeros(t,1);
index_DMA = zeros(t,nos);
index_DMS = zeros(t,1);
sum_prob_omega = zeros(nos,1);
y_fore = cell(nos,1);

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
MSFE_RW = zeros(anumber,nfocus,nfore);
MAFE_RW = zeros(anumber,nfocus,nfore);
offset = 1e-50;  % just a constant for numerical stability

%----------------------------- END OF PRELIMINARIES ---------------------------

%======================= BEGIN KALMAN FILTER ESTIMATION =======================
tic;
for irep = 1:t
    if mod(irep,ceil(t./40)) == 0
        disp([num2str(100*(irep/t)) '% completed'])
        toc;
    end
    for ss = 1:nos  % LOOP FOR 1 TO NOS VAR MODELS OF DIFFERENT DIMENSIONS        
        ss_new = index_M(ss,1);
        G = ss_new-1 + n_DMA;
        focus_vars = [];
        for ii1 = 1:nnn
            focus_vars = [focus_vars ii1:G:N*G];
        end
        [KSI_ALL,K_state] = create_KSI_DPS(N,G,p,index_M(ss,2));
%         [KSI_ALL,K_state] = create_KSI_BETA(N,G,K,index_M(ss,2));
        
        % Find sum of probabilities for DPS
        if irep>1
            sum_prob_omega(ss,1) = sum((omega_update{ss,1}(irep-1,:)).^eta);  % this is the sum of the nom model probabilities (all in the power of the forgetting factor 'eta')
        end
        for k=1:nom % LOOP FOR 1 TO NOM VAR MODELS WITH DIFFERENT DEGREE OF SHRINKAGE            
            % Predict   
            if irep==1
                theta_pred{ss,1}(:,irep,k) = zeros(K_state,1);         
                R_t{ss,1}(:,:,k) = 1*eye(K_state);           
                omega_predict{ss,1}(irep,k) = 1./nom;
            else                
                theta_pred{ss,1}(:,irep,k) = theta_update{ss,1}(:,irep-1,k);
                R_t{ss,1}(:,:,k) = S_t{ss,1}(:,:,k) + diag(diag(((1-index(k,2))./index(k,2))*S_t{ss,1}(:,:,k)));
                omega_predict{ss,1}(irep,k) = ((omega_update{ss,1}(irep-1,k)).^eta + offset)./(sum_prob_omega(ss,1) + offset);
            end
            xx = x_t{ss_new,1}((irep-1)*M(ss_new)+1:irep*M(ss_new),:)*x_t{ss_new,1}((irep-1)*M(ss_new)+1:irep*M(ss_new),:)';
            xxKSI = x_t{ss_new,1}((irep-1)*M(ss_new)+1:irep*M(ss_new),:)*KSI_ALL;
            y_t_pred{ss_new,1}(:,irep,k) = xxKSI*theta_pred{ss,1}(:,irep,k);  % this is one step ahead prediction
       
            % Prediction error
            e_t{ss,1}(:,irep,k) = y_t{ss_new,1}(irep,:)' - y_t_pred{ss_new,1}(:,irep,k);  % this is one step ahead prediction error
            
            % Update SIGMA[t], PVAR covariance matrix
            e2_t = (eye(N*G) + index(k,1)*xx)\(e_t{ss,1}(:,irep,k)*e_t{ss,1}(:,irep,k)');

            % EWMA estimator
            if irep==1
                SIGMA_t{ss,1}(:,:,irep,k) = index(k,3)*SIGMA_0{ss,1};   
            else
                SIGMA_t{ss,1}(:,:,irep,k) = index(k,3)*SIGMA_t{ss,1}(:,:,irep-1,k) + (1-index(k,3))*e2_t;
            end           

            SIGMA_NEW = (eye(N*G) + index(k,1)*xx)*(SIGMA_t{ss,1}(:,:,irep,k));

            % update theta[t] and S[t]
            Rx = R_t{ss,1}(:,:,k)*xxKSI';
            KV = SIGMA_NEW + xxKSI*Rx;
            KG = Rx/KV;
            theta_update{ss,1}(:,irep,k) = theta_pred{ss,1}(:,irep,k) + (KG*e_t{ss,1}(:,irep,k)); %#ok<*MINV>
            S_t{ss,1}(:,:,k) = R_t{ss,1}(:,:,k) - KG*(xxKSI*R_t{ss,1}(:,:,k));
      
            % Find predictive likelihood based on Kalman filter and update DPS weights     
            if irep==1
                variance = SIGMA_0{ss,1}(focus_vars,focus_vars) + xxKSI(focus_vars,:)*Rx(:,focus_vars);
            else
                variance = SIGMA_t{ss,1}(focus_vars,focus_vars,irep,k) + xxKSI(focus_vars,:)*Rx(:,focus_vars);
            end
            if det(variance) < 1e-10
                variance = abs(diag(diag(variance)));       
            end
            ymean = y_t_pred{ss_new,1}(focus_vars,irep,k);        
            ytemp = y_t{ss_new,1}(irep,focus_vars)';
            f_l{ss,1}(k,1) = mvnpdfs(ytemp,ymean,variance);       
            w_t{ss,1}(irep,k) = omega_predict{ss,1}(irep,k)*f_l{ss,1}(k,1);
        
            % Individual model forecasts for DPS
            if irep>=T_thres
                y_temp_temp = zeros(nfore,N*G,nsim);
                if fore_type == 1
                    chol_var_beta = chol(S_t{ss,1}(:,:,k))';%chol(kron(index(k,1)*eye(M(ss_new)*p),SIGMA_t{ss,1}(:,:,irep,k)))';
                    chol_var_y = chol(SIGMA_NEW);
                    % Start predictive simulation
                    for sim = 1:nsim
                        [y_temp_temp(:,:,sim)] = pvarpred(theta_update{ss,1}(:,irep,k),chol_var_beta,chol_var_y,M(ss_new),K(ss_new),p,y_t{ss_new,1},x_f{ss_new,1},nfore,irep,KSI_ALL,K_state);
                    end % End predictive simulation
                    y_fore{ss,1}(:,:,k,:) = y_temp_temp;
                else
                    beta_sim  = KSI_ALL*(theta_update{ss,1}(:,irep,k));
                    bbtemp = beta_sim(M(ss_new)+1:K(ss_new));  % get the draw of B(t) at time i=1,...,T  (exclude intercept)
                    By = zeros(M(ss_new),M(ss_new)*p);           
                    for ii = 1:p                         
                        By(:,(ii-1)*M(ss_new)+1:ii*M(ss_new)) = reshape(bbtemp((ii-1)*(M(ss_new)^2)+1:ii*(M(ss_new)^2),1),M(ss_new),M(ss_new))';
                    end
                    miu = beta_sim(1:M(ss_new));
                    VAR_MEAN = 0;
                    VAR_VAR = 0;
                    X_FORE = [y_t{ss_new,1}(irep,:) x_f{ss_new,1}(irep,1:M(ss_new)*(p-1))];
                    for ii = 1:nfore
                        VAR_MEAN =  VAR_MEAN + (By^(ii-1))*miu;
                        FORECASTS = VAR_MEAN + (By^ii)*X_FORE';
%                         VAR_VAR = VAR_VAR + (By^(ii-1))*SIGMA_NEW*(By^(ii-1));
                        y_temp_temp(ii,:,:) = repmat(FORECASTS,1,nsim) +  chol(SIGMA_NEW)'*randn(N*G,nsim);
                    end
                    y_fore{ss,1}(:,:,k,:) = y_temp_temp;
                end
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
            Yraw_f{ss_new,1} = y_t{ss_new,1}(irep+1:irep+nfore,:,:); %Pseudo out-of-sample observations                   
        else
            Yraw_f{ss_new,1} =[y_t{ss_new,1}(irep+1:t,:) ; NaN(nfore-(t-irep),M(ss_new))];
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
                ss_new = index_M(ss,1);
                G = ss_new - 1 + n_DMA;
                focus_vars=[];
                for ii1 = 1:nnn
                    focus_vars = [focus_vars ii1:G:N*G];
                end   
                temp_predict = y_fore{ss,1}(ii,focus_vars,k_max{ss,1},:).*ksi_update(irep,ss);
                weight_pred = weight_pred + temp_predict;
                mean_fore{ss,1} = mean(squeeze(y_fore{ss,1}(ii,focus_vars,k_max{ss,1},:)),2);
                cov_fore{ss,1} = cov(squeeze(y_fore{ss,1}(ii,focus_vars,k_max{ss,1},:))');
                PL(ss,1) = mvnpdfs(Yraw_f{ss_new}(ii,focus_vars)',mean_fore{ss,1},cov_fore{ss,1});
                j_in = 0;
                for j=focus_vars
                    j_in = j_in + 1;
                    pl(ss,j_in) = mvnpdfs(Yraw_f{ss_new}(ii,j)',mean(squeeze(y_fore{ss,1}(ii,j,k_max{ss,1},:))),cov(squeeze(y_fore{ss,1}(ii,j,k_max{ss,1},:))') );
                end
                Minn_gamms{ss,1}(irep-T_thres+1,1) = index(k_max{ss,1},1);
                lamb{ss,1}(irep-T_thres+1,1) = index(k_max{ss,1},2);
                kap{ss,1}(irep-T_thres+1,1) = index(k_max{ss,1},3);
            end
            
            y_t_DMA(ii,:,irep-T_thres+1) = mean(weight_pred,4);
            variance_DMA = cov(squeeze(weight_pred)');
            
            y_t_DMS(ii,:,irep-T_thres+1) = mean(y_fore{ss,1}(ii,focus_vars,k_max{ss_max},:),4);
            variance_DMS = cov(squeeze(y_fore{ss,1}(ii,focus_vars,k_max{ss_max},:))');
            
            
            LOG_PL_DMS(irep-T_thres+1,ii) = log(mvnpdfs(Yraw_f{ss_new}(ii,focus_vars)',y_t_DMS(ii,:,irep-T_thres+1)',variance_DMS) + offset);
            MAFE_DMS(irep-T_thres+1,:,ii) = abs(Yraw_f{ss_new}(ii,focus_vars) - squeeze(y_t_DMS(ii,:,irep-T_thres+1)));
            MSFE_DMS(irep-T_thres+1,:,ii) = (Yraw_f{ss_new}(ii,focus_vars) - squeeze(y_t_DMS(ii,:,irep-T_thres+1))).^2;
            
            
            LOG_PL_DMA(irep-T_thres+1,ii) = sum(log(PL + offset).*ksi_update(irep,:)');
            MAFE_DMA(irep-T_thres+1,:,ii) = abs(Yraw_f{ss_new}(ii,focus_vars) - squeeze(y_t_DMA(ii,:,irep-T_thres+1)));
            MSFE_DMA(irep-T_thres+1,:,ii) = (Yraw_f{ss_new}(ii,focus_vars) - squeeze(y_t_DMA(ii,:,irep-T_thres+1))).^2;
            
            MAFE_RW(irep-T_thres+1,:,ii) = abs(Yraw_f{ss_new}(ii,focus_vars));
            MSFE_RW(irep-T_thres+1,:,ii) = (Yraw_f{ss_new}(ii,focus_vars)).^2;
            
            j_in = 0;
            for j=focus_vars
                j_in = j_in + 1;
                logpl_DMA(irep-T_thres+1,j_in,ii) = sum(log(pl(:,j_in) + offset).*ksi_update(irep,:)');
                logpl_DMS(irep-T_thres+1,j_in,ii) = log(mvnpdfs(Yraw_f{ss_new}(ii,j)',y_t_DMS(ii,j_in,irep-T_thres+1)',variance_DMS(j_in,j_in)) + offset);
            end      
        end
    end
    
end
%======================== END KALMAN FILTER ESTIMATION ========================

%===================| PRINT RESULTS |=========================
% clc;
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
lpls_focus = mean(logpl_DMA(1:end-1,:,1));
for iii = 2:nfore
    lpls_focus = [lpls_focus; mean(logpl_DMA(1:end-iii,:,iii))];
end
disp(['    Horizon    GDP      INFL      INTR'])
disp([(1:nfore)' lpls_focus])
disp('sum of log pred likes for the key variables of interest jointly')
lpl_focus = mean(LOG_PL_DMA(1:end-1,1));
for iii=2:nfore
    lpl_focus=[lpl_focus; mean(LOG_PL_DMA(1:end-iii,iii))];
end
disp(['    Horizon   TOTAL'])
disp([(1:nfore)' lpl_focus])
disp('                      ')
disp('                      ')

% disp('==============| DMS RESULTS |==================')
% disp('MSFE for the key variables of interest')
% msfe_focus = mean(MSFE_DMS(1:end-1,:,1));
% for iii = 2:nfore
%     msfe_focus = [msfe_focus; mean(MSFE_DMS(1:end-iii,:,iii))];
% end
% disp(['    Horizon    GDP       INFL      INTR'])
% disp([(1:nfore)' msfe_focus])
% 
% disp('MAFE for the key variables of interest')
% mafe_focus = mean(MAFE_DMS(1:end-1,:,1));
% for iii = 2:nfore
%     mafe_focus=[mafe_focus; mean(MAFE_DMS(1:end-iii,:,iii))];
% end
% disp(['    Horizon    GDP       INFL      INTR'])
% disp([(1:nfore)' mafe_focus])
% 
% disp('sum of log pred likes for the key variables of interest individually')
% lpls_focus = sum(logpl_DMS(1:end-1,:,1));
% for iii = 2:nfore
%     lpls_focus = [lpls_focus; sum(logpl_DMS(1:end-iii,:,iii))];
% end
% disp(['    Horizon    GDP      INFL      INTR'])
% disp([(1:nfore)' lpls_focus])
% disp('sum of log pred likes for the key variables of interest jointly')
% lpl_focus = sum(LOG_PL_DMS(1:end-1,1));
% for iii=2:nfore
%     lpl_focus=[lpl_focus; sum(LOG_PL_DMS(1:end-iii,iii))];
% end
% disp(['    Horizon   TOTAL'])
% disp([(1:nfore)' lpl_focus])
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
    yearlab2 = yearlab(vars_Min(:,1)-1);
    ticks=1:18:length(yearlab2);  
    ticklabels=yearlab2(ticks);
    plot(final_prob,'LineWidth',3)
    set(gca,'XTick',ticks)
    set(gca,'XTickLabel',ticklabels)
    grid on
    xlim([1 length(yearlab2)])
    legend('\Xi_{1}','\Xi_{2}')
    title('Time-varying probabilities of selection of different \Xi matrices')
end
% plot predictive likelihoods over time
if print_pred == 1;
    figure
    for i = 1:nfore
        subplot(4,3,i)
        plot([cumsum(LOG_PL_DMS(1:end-i,i)), cumsum(LOG_PL_DMA(1:end-i,i))],'LineWidth',3)
        set(gca,'XTick',ticks)
        set(gca,'XTickLabel',ticklabels)
        grid on
        xlim([1 length(yearlab2)])
        legend('DMS','DMA')
        title(['Cumulative sum of total predictive likelihood h=' num2str(i)])
    end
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
    
    yearlab2 = yearlab(vars_Min(:,1)-1);
    ticks=1:18:length(yearlab2);  
    ticklabels=yearlab2(ticks);
    plot(log(vars_Min(:,2:end)),'LineWidth',3)
    set(gca,'XTick',ticks)
    set(gca,'XTickLabel',ticklabels)
    grid on
    xlim([1 length(yearlab2)])
    set(gca,'YTick',log(sigma_CC))
    set(gca,'YTickLabel', num2str(sigma_CC))    
end

clear R_t S_t theta_pred theta_0_prvar x_t
save(sprintf('%s_%g_%g.mat','TVP_PVAR_DPS_DMA',nos,nom),'-mat');