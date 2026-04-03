

clear all;
clc;
tic;
RandStream.setDefaultStream(RandStream('mt19937ar','seed',sum(100*clock)));

for var_rep = 1:9

%===========================| USER INPUT |=================================
% Model specification
lags = 2;             % Number of AR lags

forecasting = 1;      % 0: no forecasting; 1: forecasting
forecast_method = 1;  % 0: Iterated forecasts; 1: Direct forecasts
nfore = 8;            % Number of predictions steps ahead 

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
    Yraw_full = data;
    Yraw_4_lags = data;
elseif forecast_method == 1    
    Yraw_full = yfcsta(data(:,index_variable),tcode(index_variable),nfore);
    Yraw_full = Yraw_full(1:end-nfore);
    Yraw_4_lags = data(:,index_variable);
    nn_fore = nfore;
    nfore = 1;
end

% Get of observations for first period to do forecasting
first_per = 0.4;
T_full = size(Yraw_full,1);
T_thres = round(first_per*T_full);

anumber = T_full-T_thres;
MSFE_full = zeros(anumber,nfore);
MAFE_full = zeros(anumber,nfore);
PL_full   = zeros(anumber,nfore);
M_used    = zeros(anumber,1);

for sample = T_thres:T_full
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )
    clear y X P V betas sigma2
    
Yraw = Yraw_full(1:sample,:);%In-sample observations
if sample <= T_full-nfore
    Yraw_f = Yraw_full(sample+1:sample+nfore,:); %Out-of-sample observations
else
    Yraw_f = [Yraw_full(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),1)];
end
%===========================| PRELIMINARIES |==============================
% Get time series observations
traw = size(Yraw,1);

% Create RHS variables, x
if forecast_method == 0
    ylag = mlag2(Yraw_4_lags,lags);  % This routine creates the lagged dep variables   
    Z = [ones(traw-lags,1) ylag(lags+1:traw,:)];   
    m = lags + 1;
elseif forecast_method == 1       
    if lags>0
        ylag = Yraw_4_lags;
        if lags>1   
            ylag = [ylag mlag2(Yraw_4_lags,lags-1)];   
        end
    else
        ylag = [];
    end
    Z = [ones(traw-lags,1) ylag(lags+1:traw,:)];
    m = lags + 1;
end

% Correct # of observations of y after taking lags
y = Yraw(lags+1:end,:)';
t = size(y,2);
% Get OLS quantities
beta_hat = y/Z';
sigma_hat = (y'-Z*beta_hat')'*(y'-Z*beta_hat')./(t-m-1);

    
%==========Forecasting
if forecasting == 1               
    X_fore = [1 y(:,t) Z(t,2:lags)];
    y_fore_draws = zeros(10000,1);
    for i_f = 1:10000
        y_foredraws(i_f,:) = X_fore*(beta_hat' + chol(sigma_hat*inv(Z'*Z))*rand(3,1))+ sqrt(sigma_hat)*randn; %#ok<*SAGROW>
    end
end  % End forecasting nforerep times
clc;
toc; % Stop timer and print total time
%=============================GIBBS SAMPLER ENDS HERE==================================
if forecasting == 1
% Get posterior predictive median
med_forecast = median(y_foredraws,1);
% Now calculate the statistics of interest
MSFE_full(sample-T_thres+1,:) = (med_forecast - Yraw_f').^2;
MAFE_full(sample-T_thres+1,:) = abs(med_forecast - Yraw_f');
%PL_full(sample-T_thres+1,:)   = mean(PLdraws,1);
for i_I = 1:nfore
    PL_full(sample-T_thres+1,i_I)   =  ksdensity(y_foredraws(:,i_I),Yraw_f(i_I));
end
end

end %recursive forecasts
cd D:\MATLAB_CODE\DMA_TVP_VAR\competing\ols_ar\Results;
model='OLS_AR_REC';
save(sprintf('%s_%s_%g_%g.mat',model,cell2mat(ynames(index_variable)),lags,nn_fore),'-mat');
pause(3);
cd D:\MATLAB_CODE\DMA_TVP_VAR\competing\ols_ar;
end