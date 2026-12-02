%% fourier_image_basic.m
% 2D Fourier Transform of an image with advanced visualization.
% Uses ONLY base MATLAB (no toolboxes needed).
%
% HOW TO USE:
%   1. Save this file somewhere, e.g. C:\Users\you\Documents\MATLAB\
%   2. In MATLAB: Home tab > Open > pick this file
%      (or set "Current Folder" to where it is saved)
%   3. Click the green "Run" button (or type: fourier_image_basic)
%   4. A file dialog opens: pick any .jpg / .png / .tif image.
%      Cancel the dialog to use a built-in test pattern instead.
%
% Sections:
%   1. Load image
%   2. FFT: magnitude, phase, 3D spectrum
%   3. Frequency-domain filters (Gaussian / Ideal / Butterworth)
%   4. Magnitude vs phase importance (swap experiment)
%   5. Radial power spectrum (log-log)
%   6. Periodic noise removal with notch filter
%   7. Interactive filter explorer (slider + dropdown)

clear; clc; close all;

%% 1. Load image -----------------------------------------------------------
[fname, fpath] = uigetfile({'*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp', ...
                            'Image files'}, 'Select an image');
if isequal(fname, 0)
    % No file chosen: build a test image (shapes + stripes)
    [xx, yy] = meshgrid(1:256);
    I = 0.5 + 0.3*sin(xx/8) .* cos(yy/12);
    I(60:120, 80:180) = 1;
    I((xx-170).^2 + (yy-180).^2 < 40^2) = 0.1;
else
    I = double(imread(fullfile(fpath, fname)));
end
if ndims(I) == 3, I = mean(I(:,:,1:3), 3); end   % RGB -> grayscale
I = I - min(I(:));  I = I / max(I(:));            % scale to [0,1]
if max(size(I)) > 512                              % keep it fast
    step = ceil(max(size(I)) / 512);
    I = I(1:step:end, 1:step:end);
end
[M, N] = size(I);

% Centered frequency grid (matches fftshift ordering)
[u, v] = meshgrid(-floor(N/2):ceil(N/2)-1, -floor(M/2):ceil(M/2)-1);
D = sqrt(u.^2 + v.^2);                       % distance from DC component

%% 2. FFT and basic visualization -------------------------------------------
F      = fftshift(fft2(I));                  % centered spectrum
mag    = abs(F);
phs    = angle(F);
logmag = log(1 + mag);                       % log scale for visibility

figure('Name','FFT Overview','Color','w','Position',[50 50 1300 700]);
subplot(2,3,1); showImg(I);  title('Original image');
subplot(2,3,2); imagesc(logmag); axis image off; colormap(gca, jet);
colorbar; title('Log magnitude spectrum  log(1+|F|)');
subplot(2,3,3); imagesc(phs); axis image off; colormap(gca, hsv);
colorbar; title('Phase spectrum (rad)');

% 3D surface of central part of the spectrum
c = 64;  cy = floor(M/2)+1;  cx = floor(N/2)+1;
rows = max(1,cy-c):min(M,cy+c);  cols = max(1,cx-c):min(N,cx+c);
subplot(2,3,4);
surf(u(rows,cols), v(rows,cols), logmag(rows,cols), 'EdgeColor','none');
shading interp; colormap(gca, jet); view(-35, 40); camlight; lighting gouraud;
xlabel('u'); ylabel('v'); zlabel('log(1+|F|)'); title('3D spectrum (center)');

% Contour of spectrum
subplot(2,3,5);
contourf(u(rows,cols), v(rows,cols), logmag(rows,cols), 15);
axis equal tight; colorbar; title('Spectrum contours');

% Reconstruction check
subplot(2,3,6);
Irec = real(ifft2(ifftshift(F)));
showImg(Irec); title(sprintf('Reconstruction (max err = %.1e)', max(abs(Irec(:)-I(:)))));

%% 3. Frequency-domain filtering --------------------------------------------
D0 = 30;  n = 2;
H_gauss_lp = exp(-(D.^2) / (2*D0^2));
H_ideal_lp = double(D <= D0);
H_butt_lp  = 1 ./ (1 + (D./D0).^(2*n));
H_gauss_hp = 1 - H_gauss_lp;

filters = {H_gauss_lp, H_ideal_lp, H_butt_lp, H_gauss_hp};
names   = {'Gaussian LP','Ideal LP (ringing!)','Butterworth LP','Gaussian HP'};

figure('Name','Filters','Color','w','Position',[50 50 1400 650]);
for k = 1:4
    H = filters{k};
    out = real(ifft2(ifftshift(F .* H)));
    subplot(3,4,k);      imagesc(H); axis image off; colormap(gca, gray);
    title([names{k} ' mask']);
    subplot(3,4,4+k);    imagesc(log(1 + abs(F .* H))); axis image off;
    colormap(gca, jet); title('Filtered spectrum');
    subplot(3,4,8+k);    showImg(out); title('Result');
end

%% 4. Magnitude vs phase: which carries more structure? ---------------------
try
    J = imread('coins.png');
catch
    J = flipud(uint8(255*I));
end
J = double(J);  if ndims(J) == 3, J = mean(J,3); end
J = J / max(J(:));
% Resize J to M x N with plain interpolation (no toolbox needed)
[Mj, Nj] = size(J);
J = interp2(J, linspace(1,Nj,N), linspace(1,Mj,M)', 'linear');

FJ = fft2(J);  FI = fft2(I);
mixA = real(ifft2(abs(FI) .* exp(1i*angle(FJ))));   % mag of I, phase of J
mixB = real(ifft2(abs(FJ) .* exp(1i*angle(FI))));   % mag of J, phase of I

figure('Name','Magnitude vs Phase','Color','w','Position',[50 50 1300 600]);
subplot(2,2,1); showImg(I);    title('Image A');
subplot(2,2,2); showImg(J);    title('Image B');
subplot(2,2,3); showImg(mixA); title('|A| magnitude + B phase  (looks like B)');
subplot(2,2,4); showImg(mixB); title('|B| magnitude + A phase  (looks like A)');

%% 5. Radial power spectrum -------------------------------------------------
r = round(D);
P = mag.^2;
radial = accumarray(r(:)+1, P(:), [], @mean);
figure('Name','Radial Power Spectrum','Color','w');
loglog(0:numel(radial)-1, radial, 'LineWidth', 1.8);
grid on; xlabel('Radial frequency'); ylabel('Mean power');
title('Radially averaged power spectrum (natural images ~ 1/f^2)');

%% 6. Periodic noise removal with a notch filter ----------------------------
[x, y] = meshgrid(0:N-1, 0:M-1);
fu = 30;  fv = 20;                                   % noise frequency
In = I + 0.25*sin(2*pi*(fu*x/N + fv*y/M));
Fn = fftshift(fft2(In));

sigma = 4;
Hnotch = 1 - exp(-((u-fu).^2 + (v-fv).^2)/(2*sigma^2)) ...
           - exp(-((u+fu).^2 + (v+fv).^2)/(2*sigma^2));
Hnotch = max(Hnotch, 0);
Iclean = real(ifft2(ifftshift(Fn .* Hnotch)));

figure('Name','Notch Filter','Color','w','Position',[50 50 1400 600]);
subplot(2,3,1); showImg(In);                       title('Noisy image');
subplot(2,3,2); imagesc(log(1+abs(Fn))); axis image off; colormap(gca,jet);
title('Spectrum: noise appears as two spikes');
subplot(2,3,3); imagesc(Hnotch); axis image off; colormap(gca,gray);
title('Notch filter');
subplot(2,3,4); imagesc(log(1+abs(Fn.*Hnotch))); axis image off; colormap(gca,jet);
title('Spectrum after notch');
subplot(2,3,5); showImg(Iclean);                   title('Cleaned image');
subplot(2,3,6); showImg(abs(Iclean - I));          title('|Cleaned - Original|');

%% 7. Interactive filter explorer -------------------------------------------
fig = figure('Name','Interactive Filter Explorer','Color','w', ...
             'Position',[80 80 1300 520]);
ax1 = subplot(1,3,1); ax2 = subplot(1,3,2); ax3 = subplot(1,3,3);

lbl = uicontrol(fig,'Style','text','Units','normalized', ...
    'Position',[0.04 0.02 0.14 0.05],'String','D0 = 30','BackgroundColor','w');
sld = uicontrol(fig,'Style','slider','Units','normalized', ...
    'Position',[0.20 0.02 0.50 0.05],'Min',1,'Max',min(M,N)/2,'Value',30);
pop = uicontrol(fig,'Style','popupmenu','Units','normalized', ...
    'Position',[0.72 0.02 0.20 0.06], ...
    'String',{'Gaussian LP','Gaussian HP','Ideal LP','Butterworth LP','Band-pass'});

update = @(~,~) updateView(I, F, D, sld, pop, lbl, ax1, ax2, ax3);
sld.Callback = update;
pop.Callback = update;
update();

%% Local functions ----------------------------------------------------------
function updateView(I, F, D, sld, pop, lbl, ax1, ax2, ax3)
    D0 = sld.Value;
    lbl.String = sprintf('D0 = %.0f', D0);
    switch pop.Value
        case 1, H = exp(-(D.^2)/(2*D0^2));
        case 2, H = 1 - exp(-(D.^2)/(2*D0^2));
        case 3, H = double(D <= D0);
        case 4, H = 1 ./ (1 + (D./D0).^4);
        case 5
            W = D0/2;                                   % band width
            H = exp(-((D.^2 - D0^2) ./ (D*W + eps)).^2);
    end
    out = real(ifft2(ifftshift(F .* H)));

    imagesc(ax1, H); axis(ax1,'image'); axis(ax1,'off');
    colormap(ax1, gray); title(ax1, 'Filter mask H(u,v)');
    imagesc(ax2, log(1 + abs(F .* H))); axis(ax2,'image'); axis(ax2,'off');
    colormap(ax2, jet); title(ax2, 'Filtered spectrum');
    imagesc(ax3, out); axis(ax3,'image'); axis(ax3,'off');
    colormap(ax3, gray); title(ax3, 'Filtered image');
end

function showImg(A)
    % Replacement for imshow (which needs the Image Processing Toolbox)
    imagesc(A); axis image off; colormap(gca, gray);
end
