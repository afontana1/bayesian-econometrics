close all;clc;
ivar = 0;
for index_variable = [86 109]
    ivar = ivar + 1;
    jvar = 0;
    figure(ivar)
    for nfore = [1 4 8 12]
        jvar = jvar + 1;
        subplot(2,2,jvar)
        load(sprintf('%s_%s_%g_%s.mat',cell2mat(Ynames(index_variable)),'(_h_=',nfore,')'),'-mat');

        [A,B,~] = xlsread('Combined.xlsx','Data');
        [STATUS,SHEETS,FORMAT] = xlsfinfo('Combined.xlsx');
        data    = A(3:end,1+isempty(FORMAT):end);
        fcode   = A(1,1+isempty(FORMAT):end);   fcode(index_variable)=[];
        tcode   = A(2,1+isempty(FORMAT):end);      % codes for stationarity transformations
        Ynames  = B(1,2:end);  % The mnemonic for the variables in the panel
        Ydates  = B(4:end,1);
        plotdates=Ydates(T_thres+2*nfore+lags:T_full+2*nfore+lags);
        ticks = 0:12+round(nfore/4):(T_full-T_thres);
        ticklabels = plotdates(ticks+1);
      
        p = plot(1:length(plotdates),cumsum(MSFE(:,[1, 4, 8, 17])),'LineWidth',4);
        p(2).LineStyle = '--'; p(3).LineStyle = ':'; p(4).LineStyle = '-.';
        xlim([1 length(plotdates)])
        set(gca,'XTick',ticks)   
        set(gca,'XTickLabel',ticklabels)
        set(gca,'FontSize',24)
        grid on
        legend({'AR';'TVPAR';'DMA/FAC5';'VBDVS/X'},'Location','northwest')
        title(['Cumulative sum of squared errors'])
    end
end