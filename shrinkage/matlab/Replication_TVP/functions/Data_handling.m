    xdata = [X1(1:vin_obs(sample),end-sample+1) X2(1:vin_obs(sample),end-sample+1) X3(1:vin_obs(sample),end-sample+1) X4(1:vin_obs(sample),end-sample+1)...
        X5(1:vin_obs(sample),end-sample+1) X6(1:vin_obs(sample),end-sample+1) X7(1:vin_obs(sample),end-sample+1) X8(1:vin_obs(sample),end-sample+1)...
        X9(1:vin_obs(sample),end-sample+1) X10(1:vin_obs(sample),end-sample+1) X11(1:vin_obs(sample),end-sample+1) X12(1:vin_obs(sample),end-sample+1)...
        X13(1:vin_obs(sample),end-sample+1)];
        
    % Transform the series
    xtempraw = 0*xdata;     % Now transform all RHS predictors
    for i=1:size(xdata,2)  
        xtempraw(:,i) = transx(xdata(:,i),tcode(i)); 
    end
    
    Yraw = Yraw_full(1:vin_obs(sample),:);%In-sample observations

    % Get time series observations
    traw = size(Yraw,1);

    % Create RHS variables, z
         
    if lags>0
        ylag = Yraw_4_lags;
        if lags>1   
            ylag = [ylag mlag2(Yraw_4_lags,lags-1)];   
        end
    else
        ylag = [];
    end
    
 %  X = [ones(traw-lags,1) ylag(lags+1:traw,:) xtempraw(lags+1:traw,:)];
 %  k = 1 + lags + size(xdata,2);
 %   X = [ones(traw-lags,1) ylag(lags+1:traw,:)];
 %   k = 1 + lags ;
 %   X_st = [X(:,1) standardize(X(:,2:end))];
    
 %   X = [ones(traw-lags,1) mdums(lags+1:traw,2:12) ylag(lags+1:traw,:) xtempraw(lags+1:traw,:)];
 %  k = 1 + 11+ lags + size(xdata,2);
 %     X = [ones(traw-lags,1) mdums(lags+1:traw,2:12) ylag(lags+1:traw,:) ];
 %  k = 1 + 11+ lags ;
 %   X_st = [X(:,1:12) standardize(X(:,13:end))];
      X = [ones(traw-lags,1) mdums(lags+1:traw,2:12)];
   k = 1 + 11;
    X_st = [X(:,1:12)];
    % Correct # of observations of y after taking lags
    Y = Yraw(lags+1:end,:);
    t = size(Y,1)-nfore;

    % Now use in sample only the relevant (1:sample) observations
    y = Y(1:t,:)./std(Y(1:t,:));
    z = X_st(1:t,:);
    
    %forecasting with standardized data
    z_fore = X_st(t+nfore,:);
    Yraw_f = Y(t+nfore,:);
    normalization = std(Y(1:t,:));
    
    T = size(y,1); 