function [san] = sadet(yy,tsize)
% -- Tests for seasonality -- monthly
%      
%    Input:
%     y = Data series
%     tsize = size of test
%      
%    Output:
%     san = 0 no rejection
%           1 rejection
%           2 -- not enough obs 

%  Translated from the Gauss procs of Stock&Watson(2005),'Implications of
%  dynamic factor models for VAR analysis'
%  Dimitris Korobilis, June 2007

cvarsa=ones(size(yy,1),1);
idm=floor((size(yy,1)/12))+1;
for ii=1:idm
    if ii==1
        sdm = eye(12);
        
    else
        sdm = [sdm ; eye(12)]; %#ok<AGROW>
    end
end 
sdm = [cvarsa(1:size(yy,1)) sdm(1:size(yy,1),2:12)];  %matrix of regressors
temp = [yy sdm];
temp(any(isnan(temp),2),:) = []; % Remove rows with missing values
if size(temp,1) < 48
    san=2;
    retp(san);
end
yas=temp(:,1);
sdm=temp(:,2:size(temp,2));
bsa=inv(sdm'*sdm)*(sdm'*yas);
err=yas-sdm*bsa;
s2hat=sum(err.^2)/(size(yas,1)-size(sdm,2));
vb=s2hat*inv(sdm'*sdm);
wstat= bsa(2:12,:)'*inv(vb(2:12,2:12))*bsa(2:12,:);
pv=1 - chi2cdf(wstat,11);     %chi2cdf is a "Statistics Toolbox" function only
san = (pv <= tsize);