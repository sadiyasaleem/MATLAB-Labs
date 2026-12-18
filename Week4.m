%% Lab - padding and thresholding
clear; clc; close all;

I = [0 0 1 4 4 5;
     0 1 3 4 3 4;
     1 3 4 2 1 3;
     4 4 3 1 0 0;
     5 4 2 1 0 0;
     5 5 4 3 1 0];

%% padding by one pixel
c = 3;     % value for constant padding, can change this
Pzero  = padarray(I, [1 1], 0,           'both');
Pconst = padarray(I, [1 1], c,           'both');
Prep   = padarray(I, [1 1], 'replicate', 'both');

% reflection - mirror without repeating the edge pixel.
% padarray 'symmetric' repeats the edge, so for 1 layer it's the
% same as replicate. that's why I index it myself here
[r, n] = size(I);
Prefl = I([2, 1:r, r-1], [2, 1:n, n-1]);

disp('Zero padding:');        disp(Pzero)
disp('Constant padding:');    disp(Pconst)
disp('Reflection padding:');  disp(Prefl)
disp('Replication padding:'); disp(Prep)

%% thresholding (grey levels go 0 to 5)
levels = 0:5;
h = histcounts(I(:), [levels, 6]);    % should be 8 7 2 6 9 4
disp('Histogram counts for levels 0..5:'); disp(h)

T_mean   = mean(I(:));      % 2.3611
T_median = median(I(:));    % 3
[T_wcv, sw2] = otsu_within_class(I, levels);

fprintf('Mean threshold      = %.4f\n', T_mean);
fprintf('Median threshold    = %.4f\n', T_median);
fprintf('Within-class thresh = %d\n',   T_wcv);
disp('Within-class variance for t = 0..4:'); disp(sw2)

B_mean   = I > T_mean;   disp('Binary (mean):');         disp(double(B_mean))
B_median = I > T_median; disp('Binary (median):');       disp(double(B_median))
B_wcv    = I > T_wcv;    disp('Binary (within-class):'); disp(double(B_wcv))

%% fingerprint image
% from the Moodle fingerprint folder - put it next to this file
fname = 'fingerprint.png';
if isfile(fname)
    A = imread(fname);
    if size(A,3) == 3, A = rgb2gray(A); end
    A = uint8(A);

    % median is best for salt and pepper, gaussian for gaussian noise
    filterType = 'median';   % 'median', 'gaussian', 'mean' or 'none'
    switch filterType
        case 'median',   F = medfilt2(A, [3 3], 'symmetric');
        case 'gaussian', F = imgaussfilt(A, sqrt(3));
        case 'mean',     F = uint8(imfilter(double(A), ones(3)/9, 'replicate'));
        otherwise,       F = A;
    end

    tM  = mean2(F);
    tMd = median(double(F(:)));
    tW  = otsu_within_class(F, 0:255);

    figure('Name','Fingerprint');
    subplot(2,3,1); imshow(A);        title('Original');
    subplot(2,3,2); imshow(F);        title(['Filtered (' filterType ')']);
    subplot(2,3,3); imshow(F > tM);   title(sprintf('Mean, T=%.1f', tM));
    subplot(2,3,4); imshow(F > tMd);  title(sprintf('Median, T=%g', tMd));
    subplot(2,3,5); imshow(F > tW);   title(sprintf('Within-class, T=%d', tW));
else
    warning('Could not find %s so skipped the fingerprint part', fname);
end

%% within-class variance (otsu) - picks t with the smallest w0*var0 + w1*var1
function [T, sw2] = otsu_within_class(img, levels)
    h = histcounts(double(img(:)), [levels, levels(end)+1]);
    p = h / sum(h);
    L = numel(levels);
    sw2 = inf(1, L-1);
    for k = 1:L-1      % class 0 = levels 1..k, class 1 = the rest
        w0 = sum(p(1:k));  w1 = sum(p(k+1:end));
        if w0 == 0 || w1 == 0, continue; end
        m0 = sum(levels(1:k)     .* p(1:k))     / w0;
        m1 = sum(levels(k+1:end) .* p(k+1:end)) / w1;
        v0 = sum(((levels(1:k)     - m0).^2) .* p(1:k))     / w0;
        v1 = sum(((levels(k+1:end) - m1).^2) .* p(k+1:end)) / w1;
        sw2(k) = w0*v0 + w1*v1;
    end
    [~, k] = min(sw2);
    T = levels(k);
end
