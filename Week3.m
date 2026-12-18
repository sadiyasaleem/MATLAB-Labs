%% Lab - mean, median and gaussian filters
clear; clc; close all;

I = [10 20 85 97 55;
     40 60 70 66 52;
      9 70 90 87 12;
     15 54 33 60 11;
      6 26 73 59  9];

%% kernels
K_mean = ones(3)/9;     % 3x3 average

% gaussian with sigma = sqrt(3), 3x3
sigma = sqrt(3);  n = 3;
h = (n-1)/2;
[X,Y] = meshgrid(-h:h, -h:h);
G = exp(-(X.^2 + Y.^2)/(2*sigma^2));
G = G / sum(G(:));      % weights need to add up to 1
disp('Gaussian kernel:'); disp(G)

%% sliding the window myself (zero padding round the edge)
P = padarray(I, [1 1], 0, 'both');
[r, c] = size(I);
mean_manual = zeros(r,c); med_manual = zeros(r,c); gauss_manual = zeros(r,c);
for i = 1:r
    for j = 1:c
        w = P(i:i+2, j:j+2);     % 3x3 around I(i,j)
        mean_manual(i,j)  = mean(w(:));
        med_manual(i,j)   = median(w(:));
        gauss_manual(i,j) = sum(sum(w .* G));
    end
end

%% same thing with matlab's functions
mean_builtin  = imfilter(I, K_mean, 'conv', 'zeros');
med_builtin   = medfilt2(I, [3 3], 'zeros');
gauss_builtin = imfilter(I, G, 'conv', 'zeros');

%% results
disp('Mean filter:');     disp(mean_manual)
disp('Median filter:');   disp(med_manual)
disp('Gaussian filter:'); disp(gauss_manual)

tol = 1e-10;   % small tolerance because of rounding errors
fprintf('Mean   - mine matches matlab: %d\n', all(abs(mean_manual(:)  - mean_builtin(:))  < tol));
fprintf('Median - mine matches matlab: %d\n', isequal(med_manual, med_builtin));
fprintf('Gauss  - mine matches matlab: %d\n', all(abs(gauss_manual(:) - gauss_builtin(:)) < tol));

%% noisy images from the Sensing folder
% put both images next to this script and change the names
files = {'noisy1.png', 'noisy2.png'};
for k = 1:numel(files)
    if ~isfile(files{k})
        warning('Could not find %s, skipping it', files{k}); continue
    end
    A = imread(files{k});
    if size(A,3) == 3, A = rgb2gray(A); end
    A = im2double(A);

    Am = imfilter(A, K_mean, 'replicate');
    Ad = medfilt2(A, [3 3], 'symmetric');
    Ag = imfilter(A, G, 'replicate');

    figure('Name', files{k});
    subplot(2,2,1); imshow(A);  title('Noisy original');
    subplot(2,2,2); imshow(Am); title('3x3 Mean');
    subplot(2,2,3); imshow(Ad); title('3x3 Median');
    subplot(2,2,4); imshow(Ag); title('Gaussian \sigma=\surd3, 3x3');
end
