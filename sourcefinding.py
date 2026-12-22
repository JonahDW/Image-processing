#!/usr/bin/env python

import os
import sys
import ast
import json
import copy

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from argparse import ArgumentParser
from pathlib import Path

from astropy.wcs import WCS
from astropy import units as u
from astropy.table import Column, join
from astropy.coordinates import SkyCoord
from astropy.visualization.wcsaxes import SphericalCircle

import bdsf

from utils import helpers

def flag_artifacts(catalog, img, rho0=1.0):
    """
    Identify and flag artifacts

    Keyword arguments:
    catalog (table)  -- Input catalog
    img (bdsf Image) -- PyBDSF image instance

    Returns:
    Boolean array identifying suspected artifacts
    """
    catalog_coord = SkyCoord(catalog['RA'], catalog['DEC'], unit='deg', frame='icrs')

    source_snr = catalog['Peak_flux']/catalog['Isl_rms']
    distance_mod = (catalog['Sep_PC'] / rho0)**2
    bright_idx = source_snr * distance_mod > 100

    indices = []
    for source in catalog[bright_idx]:
        source_coord = SkyCoord(source['RA'], source['DEC'], unit='deg', frame='icrs')
        d2d = source_coord.separation(catalog_coord)
        close = d2d < 10*img.beam[0]*u.deg
        indices.append(np.where(np.logical_and(close, catalog['Peak_flux'] < 0.05*source['Peak_flux']))[0])

    indices = np.concatenate(indices)
    unique_indices = np.unique(indices)

    flag_close = np.zeros(len(catalog), dtype=bool)
    flag_close[unique_indices] = True

    print(f'Identified {len(unique_indices)} possible artifacts in the image')

    return flag_close

class Image:

    def __init__(self, image_name, outdir, pointing_name=None, survey_name=None):
        self.image_file = image_name

        image_basename = os.path.basename(self.image_file).rsplit('.',1)[0]
        if outdir is None:
            self.output_dir = os.path.join(os.path.dirname(self.image_file),
                                    image_basename+'_pybdsf')
        else:
            self.output_dir = outdir

        if not os.path.exists(self.output_dir):
            os.mkdir(self.output_dir)
        self.imname = os.path.join(self.output_dir, image_basename)

        # Variables to hold bdsf outputs
        self.bdsf_img = None # PyBDSF Image class holds image info
        self.galactic = False
        self.source_names = None

        self.srl_cat_file = None
        self.srl_cat      = None
        self.srl_regions  = None

        self.gaul_cat      = None
        self.gaul_cat_file = None
        self.gaul_regions  = None

        if pointing_name is not None:
            self.pointing_name = pointing_name
        else:
            self.pointing_name = None

        if survey_name is not None:
            self.survey_name = survey_name.ljust(len(survey_name)+1)
        else:
            self.survey_name = ''

    def run_bdsf(self, argfile, output_format, reuse_rmsmean=False):
        """
        Run PyBDSF on an image

        Keyword arguments:
        argfile (str)        -- Input json file with bdsf arguments
        output_format (list) -- Output format(s) of catalog
        reuse_rmsmean (bool) -- Reuse rms and mean image in image directory

        Returns:
        out_srl_cat (str)  -- Path to source catalog
        out_gaus_cat (str) -- Path to Gaussian component catalog
        img (bdsf Image)   -- PyBDSF Image instance
        """
        path = Path(__file__).parent / argfile
        with open(path) as f:
            args_dict = json.load(f)

        # Make sure tuples are correctly parsed
        if 'rms_box' in args_dict['process_image']:
            rms_box_opt = args_dict['process_image']['rms_box']
            if rms_box_opt is not None:
                args_dict['process_image']['rms_box'] = ast.literal_eval(rms_box_opt)
        if 'rms_box_bright' in args_dict['process_image']:
            rms_box_bright_opt = args_dict['process_image']['rms_box_bright']
            if rms_box_bright_opt is not None:
                args_dict['process_image']['rms_box_bright'] = ast.literal_eval(rms_box_bright_opt)

        if reuse_rmsmean:
            img = bdsf.process_image(self.image_file, **args_dict['process_image'],
                                    rmsmean_map_filename=[self.imname+'_mean.fits',
                                                          self.imname+'_rms.fits'])
        else:
            img = bdsf.process_image(self.image_file, **args_dict['process_image'])

        # Uncomment to check what is happening (and comment matplotlib Agg)
        #img.show_fit(ch0_flagged=True)

        for img_type in args_dict['export_image']:
            if args_dict['export_image'][img_type]:
                img.export_image(outfile=self.imname+'_'+img_type+'.fits', 
                                clobber=True, img_type=img_type)

        for of in output_format:
            fmt = of.lower().split(':')
            if len(fmt) == 1:
                fmt = fmt[0]
                cat_type = 'srl'
            if len(fmt) == 2:
                fmt, cat_type = fmt

            if fmt == 'ds9':
                outcatalog = self.imname+'_'+cat_type+'_bdsfcat.ds9.reg'
                img.write_catalog(outfile=outcatalog,
                                format=fmt,
                                catalog_type=cat_type,
                                clobber=True)
            elif fmt == 'kvis':
                outcatalog = self.imname+'_bdsfcat.kvis.ann'
                img.write_catalog(outfile=outcatalog,
                                format=fmt,
                                catalog_type='gaul',
                                clobber=True)
            elif fmt == 'star':
                outcatalog = self.imname+'_bdsfcat.star'
                img.write_catalog(outfile=outcatalog,
                                format=fmt,
                                catalog_type='gaul',
                                clobber=True)
            else:
                outcatalog = self.imname+'_'+cat_type+'_bdsfcat.'+fmt
                img.write_catalog(outfile=outcatalog,
                                format=fmt,
                                catalog_type=cat_type,
                                clobber=True)
                if fmt == 'fits' and cat_type == 'srl':
                    self.srl_cat_file = outcatalog
                if fmt == 'fits' and cat_type == 'gaul':
                    self.gaul_cat_file = outcatalog
        self.bdsf_img = img

    def fake_run_bdsf(self):
        """
        Fake run PyBDSF on an image, only getting image parameters

        Returns:
        img -- PyBDSF Image instance
        """
        img = bdsf.process_image(self.image_file, advanced_opts=True,
                                stop_at='read')
        self.bdsf_img = img

    def open_catalogs(self):
        """
        Open catalogues from sourcefinding
        """
        if self.srl_cat_file is not None:
            self.srl_cat = helpers.open_catalog(self.srl_cat_file)
        if self.gaul_cat_file is not None:
            self.gaul_cat = helpers.open_catalog(self.gaul_cat_file)

        if 'GLON' in self.bdsf_img.header['CTYPE1'] and 'GLAT' in self.bdsf_img.header['CTYPE2']:
            self.galactic = True

    def to_regions(self, which='srl'):
        """
        Convert catalogue to regions
        """
        if self.galactic:
            lon, lat = 'GLON', 'GLAT'
        else:
            lon, lat = 'RA', 'DEC'
        if which == 'srl' or which == 'both':
            self.srl_regions = helpers.catalog_to_regions(self.srl_cat, lon, lat)
        if which == 'gaul' or which == 'both':
            self.gaul_regions = helpers.catalog_to_regions(self.gaul_cat, lon, lat)

    def transform_cat(self, max_separation, flag_artefacts, flag_ref_dist, which='srl'):
        """
        Adjust catalogue with additional columns and metadata

        Keyword arguments:
        bdsf_img (bdsf Image)  -- Image class instance from PyBDSF
        max_separation (float) -- Maximum separation from image center
        flag_artefacts (bool)  -- Whether to flag potential artefacts
        """
        header = {}
        for i, x in enumerate(self.bdsf_img.header):
            if x != 'HISTORY':
                header[x]=self.bdsf_img.header[i]

        if which == 'srl':        
            catalog = self.srl_cat
        elif which == 'gaul':
            catalog = self.gaul_cat

        # Check if image is in galactic coordinates
        if self.galactic:
            catalog = helpers.bdsf_catalog_galactic(catalog)
            source_coord = SkyCoord(catalog['GLON'], catalog['GLAT'],
                                                unit=(u.deg,u.deg))
        else:
            source_coord = SkyCoord(catalog['RA'], catalog['DEC'],
                                                unit=(u.deg,u.deg))

        # Assign source names
        if which == 'srl':
            names = []
            # Coordinates for generating sourcenames, needs to be RA, DEC
            name_coord = SkyCoord(catalog['RA'], catalog['DEC'], unit=(u.deg,u.deg))
            for coord in name_coord:
                rastr = coord.ra.to_string(unit=u.hourangle, sep='',
                                            precision=2, pad=True)
                decstr = coord.dec.to_string(sep='', precision=1,
                                            alwayssign=True, pad=True)
                sourcestr = f'{self.survey_name}J{rastr}{decstr}'
                names.append(sourcestr)
            catalog.add_column(names, name='Source_name', index=0)

            self.source_names = copy.copy(self.srl_cat)
            self.source_names.keep_columns(['Source_name','Source_id'])

        elif which == 'gaul' and self.source_names is not None:
            # Match source names with source ids
            catalog = join(self.source_names, catalog, keys='Source_id')

        # Add distance from pointing center
        pointing_center = SkyCoord(float(header['CRVAL1'])*u.degree,
                                   float(header['CRVAL2'])*u.degree)
        sep = pointing_center.separation(source_coord)
        quality_flag = [1] * len(catalog)

        # Add columns at appropriate indices
        sep_idx = catalog.colnames.index('Total_flux')
        col_a = Column(sep, name='Sep_PC')
        col_b = Column(quality_flag, name='Quality_flag')
        catalog.add_columns([col_a, col_b],
                            indexes=[sep_idx,-1])

        # Add identifier
        if 'OBJECT' in header and self.pointing_name is None:
            pointing_name = [header['OBJECT'].replace("'","")] * len(catalog)
        if pointing_name:
            catalog.add_column(pointing_name, name='Pointing_id', index=0)

        if flag_artefacts:
            flag_close = flag_artifacts(catalog, self.bdsf_img, rho0=flag_ref_dist)
            catalog.add_column(flag_close, name='Flag_Artifact')
            # Set quality flag of artefacts
            catalog['Quality_flag'][catalog['Flag_Artifact']] = 0

        # Remove sources beyond maximum separation
        if max_separation is not None:
            catalog = catalog[catalog['Sep_PC'] < max_separation]

        # Update catalog meta
        catalog.meta['comments'] = catalog.meta['comments'][:2]
        catalog.meta.update(header)

        # Change NAXIS keywords so that astropy doesn't complain
        for key in ['NAXIS','NAXIS1','NAXIS2','NAXIS3','NAXIS4']:
            replacement = {key:key.replace('N','')}
            for k, v in list(catalog.meta.items()):
                catalog.meta[replacement.get(k, k)] = catalog.meta.pop(k)

        # Put beam and freq in header in case they're not already there
        catalog.meta['SF_BMAJ'] = self.bdsf_img.beam[0]
        catalog.meta['SF_BMIN'] = self.bdsf_img.beam[1]
        catalog.meta['SF_BPA'] = self.bdsf_img.beam[2]
        catalog.meta['SF_TELE'] = self.bdsf_img._telescope

        if which == 'srl':        
            self.srl_cat = catalog
        elif which == 'gaul':
            self.gaul_cat = catalog

    def read_alpha(self, alpha_image, which='srl'):
        """
        Determine spectral indices of the sources given alpha image

        Keyword arguments:
        image (str)       -- Name of total intensity image
        alpha_image (str) -- Name of spectral index image
        catalog (table)   -- Catalogue of sources
        regions (list)    -- Image regions corresponding to sources/Gaussians

        Returns:
        Catalog with spectral index columns added
        """
        if which == 'srl':
            regions = self.srl_regions
            catalog = self.srl_cat
        if which == 'gaul':
            regions = self.gaul_regions
            catalog = self.gaul_cat

        weight = helpers.open_fits_casa(self.image)
        alpha = helpers.open_fits_casa(alpha_image)

        # Remove degenerate axes if any
        alpha_image = np.squeeze(alpha[0].data)
        weight_image = np.squeeze(weight[0].data)

        # Get WCS from header and drop freq and stoke axes
        alpha_wcs = WCS(alpha[0].header, naxis=2)
        alpha_regions = [region.to_pixel(alpha_wcs) for region in regions]

        weight_wcs = WCS(weight[0].header, naxis=2)
        weight_regions = [region.to_pixel(weight_wcs) for region in regions]

        alpha_list, alpha_err_list = helpers.measure_image_regions(alpha_regions, alpha_image,
                                                                weight_image=weight_image,
                                                                weight_regions=weight_regions)

        a = Column(alpha_list, name='Spectral_index')
        b = Column(alpha_err_list, name='E_Spectral_index')
        catalog.add_columns([a,b], indexes=[10,10]) 

    def write_crtf_mask(self, size=1.0):
        """
        Write an output file containing sources to mask

        Keyword arguments:
        imname (str)   -- Filename of the image
        regions (list) -- Region or list of regions to write
        size (float)   -- Size multiplier of regions
        """
        regions = self.gaul_regions

        if size != 1.0:
            for region in regions:
                region.height *= size
                region.width *= size

        outfile = self.imname+'_mask.crtf'
        print(f'Wrote mask file to {outfile}')
        regions.write(outfile, format='crtf', overwrite=True)

    def plot_sf_results(self, plot_regions, plot, max_sep=None,
                        rms_image=None, flag_regions=None):
        """
        Plot the results of the sourcefinding

        Keyword arguments:
        plot_regions (list) -- List of (source) regions to plot
        plot (bool or str)  -- If string specifies output filename
        max_sep (float)     -- Maximum distance to center to include sources
        rms_image (str)     -- Filename of rms image
        flag_regions (list) -- List of regions of flagged sources
        """
        image = helpers.open_fits_casa(self.image_file)
        img = np.squeeze(image[0].data)
        vmax = np.percentile(img, 95)

        if rms_image is None:
            rms_image = self.imname+'_rms.fits'

        # If rms image exists, divide and set max to 5
        if os.path.exists(rms_image):
            rms = helpers.open_fits_casa(rms_image)
            rms_img = np.squeeze(rms[0].data)
            img = img/rms_img
            vmax = 5

        wcs = WCS(image[0].header).celestial

        fig = plt.figure(figsize=(20,20))
        ax = plt.subplot(projection=wcs)
        ax.imshow(img, origin='lower', cmap='bone', vmin=0, vmax=vmax)
        ax.set_xlabel('RA')
        ax.set_ylabel('DEC')

        for region in plot_regions:
            patch = region.to_pixel(wcs).as_artist(facecolor='none', 
                                                edgecolor='m', lw=0.25)
            ax.add_patch(patch)

        if flag_regions is not None:
            for region in flag_regions:
                patch = region.to_pixel(wcs).as_artist(facecolor='none', 
                                                    edgecolor='g', lw=0.25)
                ax.add_patch(patch)

        if max_sep is not None:
            center = (image[0].header['CRVAL1'] * u.deg, 
                      image[0].header['CRVAL2'] * u.deg)
            s = SphericalCircle(center, max_sep * u.deg,
                                edgecolor='white', facecolor='none', lw=1,
                                transform=ax.get_transform('fk5'))
            ax.add_patch(s)

        if plot is True:
            plt.savefig(self.imname+'.png', dpi=300, bbox_inches='tight')
        else:
            plt.savefig(plot, dpi=300, bbox_inches='tight')
        plt.close()

def main():

    parser = new_argument_parser()
    args = parser.parse_args()

    inpimage = args.image

    # Output options
    outdir = args.outdir
    output_format = args.output_format
    mask = args.mask

    # Additional input options
    rms_image = args.rms_image
    spectral_index = args.spectral_index
    reuse_rmsmean  = args.reuse_rmsmean
    redo_catalog   = args.redo_catalog
    parfile        = args.parfile

    # Catalog and mask options
    max_separation = args.max_separation
    size     = args.size
    survey   = args.survey
    pointing = args.pointing

    # Flagging options
    flag_artefacts = args.flag_artefacts
    flag_ref_dist  = args.flag_ref_dist

    # Plotting options
    plot = args.plot

    if parfile:
        bdsf_args = f'parsets/{parfile}.json'
    elif mask:
        bdsf_args = 'parsets/bdsf_args_mask.json'
    else:
        bdsf_args = 'parsets/bdsf_args_cat.json'

    # Standard output is source list, need Gaussian list for masking
    if mask:
        if output_format is None:
            output_format = ['fits:gaul']
        if 'fits:gaul' not in output_format:
            output_format.append('fits:gaul')
    elif output_format is None:
        output_format = ['fits:srl']

    image = Image(inpimage, outdir, pointing, survey)

    if redo_catalog:
        print(f'Using previously generated catalog and skipping sourcefinding')
        image.fake_run_bdsf()
        if mask:
            image.gausl_cat = redo_catalog
        else:
            image.srl_cat = redo_catalog
    else:
        image.run_bdsf(bdsf_args, output_format, reuse_rmsmean)

    if not image.srl_cat_file and not image.gaul_cat_file:
        print('No FITS catalog generated, no further operations are performed')
        sys.exit()
    else:
        image.open_catalogs()

    if mask:
        # Just output mask files and be done
        image.to_regions(which='gaul')
        image.write_crtf_mask(size)

    # Do catalogs, starting with source catalogue
    bdsf_cat = None
    if image.srl_cat_file is not None:
        image.transform_cat(max_separation, flag_artefacts, 
                            flag_ref_dist, which='srl')
        image.to_regions(which='srl')
        if spectral_index:
            image.read_alpha(spectral_index, which='srl')        

        print('Wrote updated catalog to '+image.srl_cat_file)
        image.srl_cat.write(image.srl_cat_file, overwrite=True)
        bdsf_cat = image.srl_cat
        bdsf_regions = image.srl_regions

    # Gaussian catalogue
    if image.gaul_cat_file is not None:
        image.transform_cat(max_separation, flag_artefacts, 
                            flag_ref_dist, which='gaul')
        image.to_regions(which='gaul')
        if spectral_index:
            image.read_alpha(spectral_index, which='gaul')

        print('Wrote updated catalog to '+image.gaul_cat_file)
        image.gaul_cat.write(image.gaul_cat_file, overwrite=True)
        if bdsf_cat is None:
            bdsf_cat = image.gaul_cat
            bdsf_regions = image.gaul_regions

    if plot:
        if flag_artefacts:
            flag_regions = helpers.catalog_to_regions(bdsf_cat[bdsf_cat['Flag_Artifact'] == True])
        else:
            flag_regions = None
        image.plot_sf_results(bdsf_regions, plot, 
                              max_separation,
                              rms_image, flag_regions=flag_regions)

    # Make sure the log file is in the output folder
    logname = inpimage+'.pybdsf.log'
    os.system(f'mv {logname} {image.output_dir}')

def new_argument_parser():

    parser = ArgumentParser()

    parser.add_argument("image", type=str,
                        help="""Name of the image to perform sourcefinding on.""")
    parser.add_argument("-o", "--output_format", nargs='+', default=None,
                        help="""Output format of the catalog, supported formats are: 
                                ds9, fits, star, kvis, ascii, csv. In case of fits, 
                                ascii, ds9, or csv, additionally choose output catalog 
                                as either source list (srl) or gaussian list (gaul), 
                                default srl. Currently, only fits and csv formats 
                                can be used for further processing. Input can be multiple
                                entries, e.g. -o fits:srl ds9 (default = fits:srl).""")
    parser.add_argument("--parfile", default=None, type=str,
                        help="Specify PyBDSF parameter file, without .json extension.")
    parser.add_argument("--mask", action='store_true',
                        help="""If specified, mask parameter file 'bdsf_args_mask' is used, 
                                and crtf mask file is produced.""")
    parser.add_argument("--outdir", default=None, type=str, 
                        help="Name of directory to place output (default = image directory).")
    parser.add_argument("--size", default=1.0, type=float,
                        help="""If masking, multiply the size of the masks by this
                                amount (default = 1.0).""")
    parser.add_argument("--plot", nargs="?", const=True,
                        help="""Plot the results of the sourcefinding as a png of the 
                                image with sources overlaid, optionally provide an 
                                output filename (default = no plot).""")
    parser.add_argument("--spectral_index", nargs="?", const=True,
                        help="""Measure the spectral indices of the sources using a 
                                specified spectral index image. Can be FITS or CASA format.
                                (default = do not measure spectral indices).""")
    parser.add_argument("--max_separation", default=None, type=float,
                        help="""Only include sources in the final catalogue within a 
                                specified distance (in degrees) from the image centre. 
                                (default = include all sources)""")
    parser.add_argument("--flag_artefacts", action='store_true', 
                        help="""Add column for flagging artefacts around 
                                bright sources (default = do not flag)""")
    parser.add_argument("--flag_ref_dist", default=1.0, type=float,
                        help="""Distance modifier for flagging around bright sources.
                                A source at this distance with a SNR > 100 is 
                                considered as a bright source for flagging (default = 1 deg).
                            """)
    parser.add_argument("--rms_image", default=None, 
                        help="""Specify RMS alternative image to use for plotting 
                                (default = use RMS image from sourcefinding)""")
    parser.add_argument("--reuse_rmsmean", action='store_true',
                        help="Use already present rms and mean images for sourcefinding.")
    parser.add_argument("--survey", default=None, 
                        help="Name of the survey to be used in source names.")
    parser.add_argument("--pointing", default=None, type=str,
                        help="""Name of the pointing to be used in the pointing id. 
                                (default = 'OBJECT' from image header).""")
    parser.add_argument("--redo_catalog", default=None,
                        help="""Specify catalog file if you want some part of the process
                                to be redone, but want to skip sourcefinding""")
    return parser

if __name__ == '__main__':
    main()
