function [Y,series,dates,tcode] = Prepare_data(VAR_size)

SMALL = [32,98,71];
MEDIUM  = [SMALL,119,24,126,77];
LARGE = [MEDIUM, 1,2,3,4,5,66,65,72,91,89,88,90,63];
XLARGE  = [LARGE, 57,58,59,118,69,67,68,70,78,79,73,74,75,76,20,21,22,45,96,6];
HUGE   = [XLARGE, 7,8,9,10,11,12,19,23,25,31,33,34,35,36,46,47,48,53,54,55,56,64,80,81,82,83,84,85,86,87,92,93,94,95,97,99,116,117,126,127]; % dropped TOTRESNS, NONBORRES
GIGANTIC   = [XLARGE, 7,8,9,10,11,12,13,14,15,16,17,18,19,23,25,26,27,28,29,30,31,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,64,80,81,82,83,84,85,86,87,92,93,94,95,97,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,120,121,122,123,124,125,127]; % dropped TOTRESNS, NONBORRES
%% Read in the data
[A,B,FREDMD] = xlsread('FREDMD.xlsx','DATA');
save([pwd,'/data/FREDMD.mat'],'FREDMD');

DATA   = A(2:end,1:end);
tcode = A(1,1:end); %% Vector of transformations
series = B(1,2:end); %% The mnemonic for the variables in the panel
dates = B(3:end,1);  %% Dates of observations

% Transform variables
Y = NaN(size(DATA));
for i = 1:size(Y,2)
    if tcode(i) == 5 || tcode(i) == 6
        Y(:,i) = 100*transxf(DATA(:,i),tcode(i));
    else
        Y(:,i) = transxf(DATA(:,i),tcode(i));
    end        
end

eval(['Y = Y(3:end,',VAR_size,');']);
eval(['series = series(',VAR_size,');']);
eval(['tcode = tcode(',VAR_size,');']);
dates = dates(3:end);

% T=size(Y,1);
% for i=1:size(Y,2)
%     yt_0=[ones(T-1,1) Y(1:end-1,i)];
%     yt_1=Y(2:end,i);
%     coeff = yt_0\yt_1
%     ARresid(:,i)=yt_1-yt_0*(yt_0\yt_1); %#ok<SAGROW>
% end

