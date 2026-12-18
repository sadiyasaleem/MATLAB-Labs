%% Lab - adaptive and multi-level thresholding
% within-class variance (Otsu), entropy (Kapur), min cross-entropy (Li)
clear; clc; close all;

I = [0 0 1 4 4 5;
     0 1 3 4 3 4;
     1 3 4 2 1 3;
     4 4 3 1 0 0;
     5 4 2 1 0 0;
     5 5 4 3 1 0];

levels = 0:5;
h = histcounts(I(:), [levels, 6]);    % 8 7 2 6 9 4
p = h / sum(h);

%% one threshold
[T_wcv,   s1] = multi_threshold(p, levels, 1, 'wcv');     % smallest within-class variance
[T_kapur, s2] = multi_threshold(p, levels, 1, 'kapur');   % biggest total entropy
[T_li,    s3] = li_cross_entropy(h, levels);              % smallest cross-entropy

fprintf('Within-class variance : T = %d\n', T_wcv);
fprintf('Entropy (Kapur)       : T = %d\n', T_kapur);
fprintf('Min cross-entropy (Li): T = %d\n', T_li);

disp('Binary, within-class variance (I > T):'); disp(double(I > T_wcv))
disp('Binary, entropy (I > T):');               disp(double(I > T_kapur))
disp('Binary, min cross-entropy (I > T):');     disp(double(I > T_li))

%% two thresholds -> 3 classes
T2_wcv   = multi_threshold(p, levels, 2, 'wcv');
T2_kapur = multi_threshold(p, levels, 2, 'kapur');
fprintf('Multi-level within-class variance: T = [%d %d]\n', T2_wcv);
fprintf('Multi-level entropy (Kapur)      : T = [%d %d]\n', T2_kapur);

L_wcv = (I > T2_wcv(1)) + (I > T2_wcv(2));   % gives labels 0, 1, 2
disp('Multi-level labels (within-class variance):'); disp(L_wcv)

%% adaptive - compare each pixel to the mean of its 3x3 neighbours
localMean = imfilter(double(I), ones(3)/9, 'replicate');
B_adapt = double(I) > localMean;
disp('Adaptive (3x3 local mean):'); disp(double(B_adapt))

%% week 5 images
% get them from the Moodle week 5 page and change the names below
files = {'week5_image1.png', 'week5_image2.png'};
for k = 1:numel(files)
    if ~isfile(files{k})
        warning('Could not find %s, skipping it', files{k}); continue
    end
    A = imread(files{k});
    if size(A,3) == 3, A = rgb2gray(A); end
    A = uint8(A);

    % clean up noise first - median for salt & pepper, gaussian otherwise
    F = medfilt2(A, [3 3], 'symmetric');

    lv = 0:255;
    hh = histcounts(double(F(:)), [lv, 256]);  pp = hh / sum(hh);
    tW = multi_threshold(pp, lv, 1, 'wcv');
    tK = multi_threshold(pp, lv, 1, 'kapur');
    tL = li_cross_entropy(hh, lv);
    tM = multi_threshold(pp, lv, 2, 'wcv');
    ad = imbinarize(F, adaptthresh(F, 0.5));   % local threshold

    figure('Name', files{k});
    subplot(2,4,1); imshow(A);        title('Original');
    subplot(2,4,2); imshow(F);        title('Filtered');
    subplot(2,4,3); imshow(F > tW);   title(sprintf('Within-class T=%d', tW));
    subplot(2,4,4); imshow(F > tK);   title(sprintf('Entropy T=%d', tK));
    subplot(2,4,5); imshow(F > tL);   title(sprintf('Min cross-entropy T=%d', tL));
    subplot(2,4,6); imshow(uint8((double(F>tM(1)) + double(F>tM(2)))*127.5)); ...
        title(sprintf('Multi-level T=[%d %d]', tM));
    subplot(2,4,7); imshow(ad);       title('Adaptive (local)');
end

%% tries every combination of K thresholds and keeps the best one
% uses cumulative sums so each class sum is just a subtraction
function [T, score] = multi_threshold(p, levels, K, method)
    L  = numel(levels);
    P0 = [0 cumsum(p)];                     % running sum of p
    M0 = [0 cumsum(levels .* p)];           % running sum of i*p
    S0 = [0 cumsum(levels.^2 .* p)];        % running sum of i^2*p
    plogp = p .* log(p); plogp(p == 0) = 0;
    Q0 = [0 cumsum(plogp)];                 % running sum of p*ln(p)
    combos = nchoosek(1:L-1, K);
    score  = nan(size(combos,1), 1);
    for r = 1:size(combos,1)
        edges = [0 combos(r,:) L];          % class m goes from edges(m)+1 to edges(m+1)
        total = 0; ok = true;
        for m = 1:K+1
            a = edges(m)+1; b = edges(m+1);
            w = P0(b+1) - P0(a);
            if w <= 0, ok = false; break; end
            if strcmp(method, 'wcv')        % w*var = sum(i^2 p) - (sum(i p))^2 / w
                total = total + (S0(b+1)-S0(a)) - (M0(b+1)-M0(a))^2 / w;
            else                            % entropy = ln(w) - sum(p ln p)/w
                total = total + log(w) - (Q0(b+1)-Q0(a)) / w;
            end
        end
        if ok, score(r) = total; end
    end
    if strcmp(method, 'wcv'), [~, k] = min(score); else, [~, k] = max(score); end
    T = levels(combos(k,:));
end

%% Li's minimum cross-entropy
% I add 1 to every grey level, otherwise ln(mean) breaks when level 0 is used
function [T, eta] = li_cross_entropy(h, levels)
    g = levels + 1;
    L = numel(levels);
    eta = inf(1, L-1);
    for t = 1:L-1
        n1 = sum(h(1:t));  n2 = sum(h(t+1:end));
        if n1 == 0 || n2 == 0, continue; end
        m1 = sum(g(1:t)     .* h(1:t));
        m2 = sum(g(t+1:end) .* h(t+1:end));
        eta(t) = -(m1*log(m1/n1) + m2*log(m2/n2));
    end
    [~, k] = min(eta);
    T = levels(k);
end
