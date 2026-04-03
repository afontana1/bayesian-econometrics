%Gary is now cutting down Dimitris' code to focus on the AR case
%==========================================================================
% TVP_SHRINK_INFL.m
% Code to replicate results for Belmonte, Koop & Korobilis (2011)
%--------------------------------------------------------------------------
% The final state-space form of the model is:
%
%            y[t+h]  = b x[t] + omega b*[t] x[t] + e[t+h]
%            b*[t]   = b*[t-1] + u[t]
% 
% where e[t]~N(0,sigma2), u[t]~N(0,1) and b*[t] = b[t]/omega.
%--------------------------------------------------------------------------
% Written by Dimitris Korobilis, 2011
% CORE, Universite Catholiue de Louvain
%==========================================================================

% Reset everything, clear memory and screen
clear all;
clc;
% Reset the random seed
RandStream.setDefaultStream(RandStream('mt19937ar','seed',sum(100*clock)));
% Start clock
tic;
% Add path of random number generators
addpath('functions')
addpath('data')

%===========================| USER INPUT |=================================
% Set some Gibbs-related preliminaries
nsave = 100;          % Number of draws to save
nburn = 10;          % Number of draws to discard
ntot = nsave + nburn;  % Number of total draws
it_print = 250;        % Print on the screen every "it_print"-th iteration

% Model specification
dependent = 1;        % 1: use HICP_CORE; 2: use HICP_TOTAL
constant = 1;         % 0: no intercept; 1: intercept
lags = 1;             % Number of AR lags of the dependent variable
variance = 1;         % 1: Stochastic Volatility; 2: Constant variance

LASSO = 1;            % 1: LASSO everywhere;
                      % 2: LASSO only on the initial condition
                      % 3: LASSO only on the state variance omega
                      % 4: No LASSO

% Forecasting
forecasting = 1;      % 0: no forecasting; 1: forecasting
nfore = 12;            % Number of predictions steps ahead (h-steps)

%========= PRIORS
% Prior on the LASSO regularization parameters, lambda2 (for the initial condition):
a1_l = 1; a2_l = .1;
a1_l = 0.001; a2_l = 0.001;

% Prior on the LASSO regularization parameters, kappa2 (for the variance of the state):
a1_k = 1; a2_k = .1;
a1_k = 0.001; a2_k = 0.001;

% Prior on stochastic volatility:   
% Initial condition, log(sigma_0) ~ N(log(sigma_OLS),I_n)   
sigma_prmean = -5;
sigma_prvar = 0.5;
    
% Volaitlity variance, W ~ IW(k2_W*(1+dimension(W))*I_n,(1+dimension(W)))
W_prmean = 1e-4;   
W_prvar = 2;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%% DO NOT "TOUCH" ANYTHING BEYOND THIS POINT%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%============================| LOAD DATA |=================================
% Load the EU inflation series
load HICP_CORE.dat; load HICP_TOTAL.dat;
load yearlab.mat;
load vintages.mat;
% Load the explanatory variables
load X1.dat;load X2.dat;load X3.dat;load X4.dat;load X5.dat;load X6.dat;load X7.dat;
load X8.dat;load X9.dat;load X10.dat;load X11.dat;load X12.dat;load X13.dat;
load Xnames.mat;
load tcode.dat;
%---------------

if dependent == 1 
    Yraw_full = yfcst(HICP_CORE,5,nfore);
    Yraw_full = Yraw_full(1:end-nfore);
    Yraw_4_lags = transx(HICP_CORE,5);
elseif dependent == 2
    Yraw_full = yfcst(HICP_TOTAL,5,nfore);
    Yraw_full = Yraw_full(1:end-nfore);
    Yraw_4_lags = transx(HICP_TOTAL,2);
end
vin_obs = 83:202;

anumber = size(vintages,1);
MSFE_full = zeros(anumber,1);
MAFE_full = zeros(anumber,1);
PL_full   = zeros(anumber,1);
PL1_full   = zeros(anumber,1);
logPL_full   = zeros(anumber,1);
MSFE1_full=zeros(anumber,1);

for sample = 1:120-nfore
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(120-nfore)] )
    clear xdata;
    
    Data_handling  
  %  if sample == 1
    Initialize_matrices
  %  else
  %      Initialize_storage
  %  end

%============================= START SAMPLING ===================================
%================================================================================
disp('Number of iterations');
pmean=0;
pl1=0;
logpred=0;
for irep = 1:ntot
        % Print iterations   
        if mod(irep,it_print) == 0
            disp(irep);toc;
        end
        
        temp = 1./sigtS;
        inv_sigma2 = diag(temp); %This is the inverse of the SV: ( exp(h[t]/2) )^2
        
        %% STEP I: sampling initial condition b0
        y_tilde = (y - XB);  
        Dinv =  ((z'*inv_sigma2*z) + Vb0_inv)\eye(k); 
        Sigma_b0 = Dinv ;
        mean_b0 = Dinv*(z'*inv_sigma2*y_tilde); 
        b0 = mean_b0 + chol(Sigma_b0)'*randn(k,1);

        if LASSO==1 || LASSO==2
            %% STEP II: Sample tau2 and update Cinv
            mean_tau2 = sqrt(lambda2./(b0.^2));
            var_tau2 = lambda2.*ones(k,1);
            inv_tau2 = inv_gaussian_generator(mean_tau2,var_tau2,k) +1e-8;
            Vb0_inv = diag(inv_tau2) ;

            %% STEP III: Sample lambda2 (lasso parameter)
            shape_t = k + a1_l;
            tau2 = 1./inv_tau2; 
            scale_t = 0.5*sum(tau2) + a2_l;
            lambda2 = gamrnd(shape_t,1/scale_t, 1,1);
        end
        
        %% STEP IV: sample omegas
        centered = y - (z*b0);
        Z = (z.*smoothed_states);
        Ainv = ((Z'*inv_sigma2*Z) + Vomega_inv)\eye(k); 
        Sigma_omega = Ainv ; 
        mean_omega = Ainv *(Z'*inv_sigma2*centered);
        omega = mean_omega + chol(Sigma_omega)'*randn(k, 1);

        if LASSO==1 || LASSO==3
            %% STEP V: sample epsilon2
            mean_ksi2 = sqrt(kappa2./(omega.^2));       
            var_ksi2 = kappa2.*ones(k,1);
            inv_ksi2 = inv_gaussian_generator(mean_ksi2,var_ksi2,k) +1e-8;
            Vomega_inv = diag(inv_ksi2);
 
            %% STEP VI: Sample kappa2
            shape_k = k + a1_k;
            ksi2 = 1./inv_ksi2; 
            scale_k = 0.5*sum(ksi2) + a2_k;
            kappa2 = gamrnd(shape_k,1/scale_k, 1,1);
        end
        
        %% STEP VII: Now update tvp with updated omega and sigma2 parameters
        Z = (z.*repmat(omega',T,1)) ;
        Intercept = (z*b0);
        [smoothed_states,loglik] = carter_kohn((y-Intercept)',Z,sigtS,eye(k),k,1,T,zeros(k,1),zeros(k,k));
        
        s1 = rand(1,1);
        if s1>0.5 % we implement a switch in sign with probability 0.5 in omegas and regressors
            omega = -omega;
            smoothed_states = -smoothed_states;
        end
        
        % update regressors and residuals for next iteration.
        XB = ((z .* smoothed_states)*omega); 
        e = (y - XB - Intercept);
        
        if variance == 1   % Use stochastic volatility specification
            Stochastic_Volatility
        elseif variance == 2 % Use constant volatility specification
            shape_sigma2 = 0.5 * (T);       
            scale_sigma2 = 0.5 * (e'*e);       
            sigma2 = 1.0 ./ (gamrnd(shape_sigma2,(1.0/scale_sigma2),1,1));
            sigtS = sigma2*ones(T,1);
        end
            
                
        %================Save post burn-in draws
        if irep>nburn          
            storage_b0(:,irep-nburn) = b0;
          storage_tau2(:,irep-nburn) = 1./inv_tau2;
            storage_ksi2(:,irep-nburn) = 1./inv_ksi2;
            storage_lambda(1,irep-nburn) = sqrt(lambda2);
            storage_kappa(1,irep-nburn) = sqrt(kappa2);
            storage_omega(:,irep-nburn)  = omega;
            storage_Bt = storage_Bt + smoothed_states;
            storage_St = storage_St + sigtS;
            storage_W(1,irep-nburn) = Wdraw;
            
            if forecasting == 1                
    %            y_fore  = z_fore*b0 +  (z_fore.*smoothed_states(T,:))*omega + sqrt(sigtS(T))*randn;
    %            y_foredraws(irep-nburn,:) = y_fore*normalization;
                mu1= z_fore*b0 +  (z_fore.*smoothed_states(T,:))*omega;
                sigma1= sqrt(sigtS(T));
                
                 predmean=mu1*normalization;
                 normpredvar=(sigma1*normalization)^2;
     %           pred=normpdf(Yraw_f,predmean,sqrt(normpredvar));
     %           pl1 = pl1 + pred; 
                 
                 lpred=lognorden(predmean,normpredvar,Yraw_f);
                logpred= logpred + lpred;
                pmean= pmean + predmean;
     %           [predmean Yraw_f normpredvar lpred]
            
            end
        end
end
%===============================| GIBBS ENDS HERE |=========================
storage_Bt = storage_Bt./nsave;
storage_St = storage_St./nsave;
if forecasting == 1
    % Get posterior predictive median
%    med_forecast = median(y_foredraws,1);
    % Now calculate the statistics of interest
%    MSFE_full(sample,:) = (med_forecast - Yraw_f).^2;
%    MAFE_full(sample,:) = abs(med_forecast - Yraw_f);
%    PL_full(sample,1)   =  ksdensity(y_foredraws,Yraw_f);
%    PL1_full(sample,1) = pl1/nsave;
    logPL_full(sample,1) = logpred/nsave;
    MSFE_full(sample,:) = (pmean/nsave - Yraw_f).^2;
    MAFE_full(sample,:) = abs(pmean/nsave - Yraw_f);
end

end %recursive forecasts
% cd C:\MATLAB_CODE\TVP_shrinkage_LASSO\Results;
% model='TVP_shrinkage';
% save(sprintf('%s_%s_%g_%g.mat',model,'CPI',lags,nfore),'-mat');
% cd C:\MATLAB_CODE\TVP_shrinkage_LASSO;