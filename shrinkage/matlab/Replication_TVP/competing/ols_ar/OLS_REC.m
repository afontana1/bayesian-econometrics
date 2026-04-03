

clear all;
clc;
tic;
RandStream.setDefaultStream(RandStream('mt19937ar','seed',sum(100*clock)));

for var_rep = 1:9

%===========================| USER INPUT |=================================
% Model specification
lags = 2;             % Number of AR lags

forecasting = 1;      % 0: no forecasting; 1: forecasting
forecast_method = 0;  % 0: Iterated forecasts; 1: Direct forecasts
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
[traw,M] = size(Yraw_full); % M is the dimensionality of Y
ylag = mlag2(Yraw_full,lags);  % This routine creates the lagged dep variables   
Ylag = ylag(lags+1:end,:);

% Create RHS variables, x
if forecast_method == 0
    ylag = mlag2(Yraw_full,lags);  % This routine creates the lagged dep variables
    Xs = [ones(traw-lags,1) ylag(lags+1:traw,:)];   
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
    Xs = [ones(traw-lags,1) ylag(lags+1:traw,:)];
    m = lags + 1;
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
    
    %In-sample observations
    y = Yraw(1:sample,:);
    Z = Xs(1:sample,:);
    T = size(y,1);
    
    if sample <= T_full-nfore
        Yraw_f = Yraw(sample+1:sample+nfore,:); %Out-of-sample observations
    else
        Yraw_f = [Yraw(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),1)];
    end
%===========================| PRELIMINARIES |==============================
% Get time series observations
traw = size(Yraw,1);

% Get OLS quantities
beta_hat = y'/Z';
sigma_hat = (y-Z*beta_hat')'*(y-Z*beta_hat')./(t-m-1);
    
%==========Forecasting
if forecasting == 1
    X_fore = [y(end,:) Z(end,2:lags)];
    if forecast_method == 0
        miu = [beta_hat(1,1); zeros(lags-1,1)];
        beta_fore = [beta_hat(2:end) ; eye(lags-1) zeros(lags-1,1)];
        ar_mean = 0;
        for ii = 1:nfore
            ar_mean =  ar_mean + (beta_fore^(ii-1))*miu;
            FORECASTS = ar_mean + (beta_fore^ii)*X_fore';
            y_fore(ii,:) = FORECASTS(1,1);
        end
    elseif forecast_method == 1
        y_fore = X_fore*beta_hat;
    end
end  % End forecasting nforerep times
clc;
toc; % Stop timer and print total time
%=============================GIBBS SAMPLER ENDS HERE==================================
if forecasting == 1
% Get posterior predictive median
med_forecast = y_fore;
% Now calculate the statistics of interest
MSFE_full(sample-T_thres+1,:) = (med_forecast - Yraw_f).^2;
MAFE_full(sample-T_thres+1,:) = abs(med_forecast - Yraw_f);
end

end %recursive forecasts
cd D:\MATLAB_CODE\DMA_TVP_VAR\competing\ols_ar\Results;
model='OLS_AR_REC';
save(sprintf('%s_%s_%g_%g.mat',model,cell2mat(ynames(index_variable)),lags,nn_fore),'-mat');
pause(3);
cd D:\MATLAB_CODE\DMA_TVP_VAR\competing\ols_ar;
end