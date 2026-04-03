function lmndens = lognorden(amean,avar,apoint)
%log of the  normal density with mean amean
%and variance avar, evaluated at a point apoint



lmndens = -.5*log(2*pi) -.5*log(avar) -0.5*((apoint-amean)^2)/avar;



