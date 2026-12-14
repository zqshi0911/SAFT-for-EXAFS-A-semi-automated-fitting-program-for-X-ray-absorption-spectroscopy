#!/usr/bin/env perl
# Reusable JSON-in / JSON-out Demeter 0.9.26 (Athena/Artemis/IFEFFIT/FEFF6) driver
# Called by xas_autofit.demeter_bridge via subprocess.

use strict;
use warnings;
use JSON::PP qw(decode_json encode_json);
use File::Path qw(make_path);
use File::Spec;
use File::Temp qw(tempdir);
use File::Copy qw(copy);
use Demeter;

Demeter->set_mode(screen => 0, plotwith => 'gnuplot');

my ($req_file, $res_file) = @ARGV;
die "Usage: demeter_runner.pl <request.json> <response.json>\n"
    unless defined $req_file && defined $res_file;

my $raw_json;
{
    open my $rfh, '<', $req_file or die "Cannot read $req_file: $!";
    local $/;
    $raw_json = <$rfh>;
    close $rfh;
}

my $req = decode_json($raw_json);
my $action = $req->{action} || die "Missing 'action' in request JSON";

my $response = {};
eval {
    if ($action eq 'inspect_prj') {
        $response = do_inspect_prj($req);
    } elsif ($action eq 'preprocess') {
        $response = do_preprocess($req);
    } elsif ($action eq 'fit') {
        $response = do_fit($req);
    } else {
        die "Unknown action: $action";
    }
    $response->{ok} = JSON::PP::true;
};
if ($@) {
    $response = {
        ok    => JSON::PP::false,
        error => "$@",
    };
}

open my $wfh, '>', $res_file or die "Cannot write $res_file: $!";
print $wfh encode_json($response);
close $wfh;

# Avoid Demeter/Larch END-block noise on clean exit
POSIX::_exit(0) if eval { require POSIX; 1 };
exit(0);

# ---------------------------------------------------------------------------
sub _to_num_array {
    my @vals = @_;
    return [ map { defined($_) ? 0.0 + $_ : 0.0 } @vals ];
}

sub _load_data_object {
    my ($dcfg) = @_;
    my $file = $dcfg->{file} or die "Missing data.file";
    my $kind = $dcfg->{data_kind} || 'xmu';
    my $data;

    if ($kind eq 'athena_prj') {
        my $prj = Demeter::Data::Prj->new(file => $file);
        my $grp = $dcfg->{prj_group};
        if (defined $grp && $grp =~ /^\d+$/) {
            $data = $prj->record(int($grp));
        } elsif (defined $grp && length($grp)) {
            my @entries = @{$prj->entries};
            my $matched;
            for my $i (0 .. $#entries) {
                my $cand = $prj->record($i + 1);
                my $cname = $cand->name || '';
                if ($cname eq $grp || lc($cname) eq lc($grp)) {
                    $matched = $cand;
                    last;
                }
            }
            die "Athena .prj group '$grp' not found in $file" unless defined $matched;
            $data = $matched;
        } else {
            $data = $prj->record(1);
        }
    } elsif ($kind eq 'chi_k') {
        $data = Demeter::Data->new(
            file     => $file,
            name     => $dcfg->{name} || 'sample',
            datatype => 'chi',
        );
    } else {
        $data = Demeter::Data->new(
            file        => $file,
            name        => $dcfg->{name} || 'sample',
            energy      => $dcfg->{energy_expr} || '$1',
            numerator   => $dcfg->{numerator_expr} || '$2',
            denominator => $dcfg->{denominator_expr} || '1',
            ln          => $dcfg->{use_ln} ? 1 : 0,
        );
    }

    # Apply explicit preprocessing / FT / fit window parameters when provided
    $data->bkg_e0($dcfg->{e0})             if defined $dcfg->{e0};
    $data->bkg_rbkg($dcfg->{rbkg})         if defined $dcfg->{rbkg};
    $data->fft_kmin($dcfg->{kmin})         if defined $dcfg->{kmin};
    $data->fft_kmax($dcfg->{kmax})         if defined $dcfg->{kmax};
    $data->fft_dk($dcfg->{dk})             if defined $dcfg->{dk};
    $data->fft_kwindow($dcfg->{kwindow})   if defined $dcfg->{kwindow};
    $data->bft_rmin($dcfg->{rmin})         if defined $dcfg->{rmin};
    $data->bft_rmax($dcfg->{rmax})         if defined $dcfg->{rmax};
    $data->bft_dr($dcfg->{dr})             if defined $dcfg->{dr};
    $data->bft_rwindow($dcfg->{rwindow})   if defined $dcfg->{rwindow};
    $data->fit_space($dcfg->{fit_space})   if defined $dcfg->{fit_space};

    if (defined $dcfg->{kweights} && ref($dcfg->{kweights}) eq 'ARRAY') {
        my %kw = map { int($_) => 1 } @{$dcfg->{kweights}};
        $data->fit_k1($kw{1} ? 1 : 0);
        $data->fit_k2($kw{2} ? 1 : 0);
        $data->fit_k3($kw{3} ? 1 : 0);
        # Set primary display kweight (highest weight in list, typically 2 or 3)
        my $disp_kw = $kw{3} ? 3 : ($kw{2} ? 2 : 1);
        $data->po->kweight($disp_kw);
    } else {
        $data->po->kweight(2);
    }

    $data->_update('bft');
    return $data;
}

sub do_inspect_prj {
    my ($req) = @_;
    my $prj = Demeter::Data::Prj->new(file => $req->{file});
    my @entries = @{$prj->entries};
    my @names;
    my @details;
    for my $i (0 .. $#entries) {
        my $d = $prj->record($i + 1);
        $d->fft_kmin(3.0);
        $d->fft_kmax(12.0);
        $d->po->kweight(3);
        $d->_update('bft');
        my $gname = $d->name || ("Group_" . ($i + 1));
        push @names, $gname;
        my @r = $d->get_array('r');
        my @mag = $d->get_array('chir_mag');
        my ($p_h, $hi_sum, $hi_n) = (0, 0, 0);
        for my $j (0 .. $#r) {
            if ($r[$j] >= 1.0 && $r[$j] <= 3.5 && $mag[$j] > $p_h) {
                $p_h = $mag[$j];
            }
            if ($r[$j] >= 6.0 && $r[$j] <= 9.5) {
                $hi_sum += $mag[$j] * $mag[$j];
                $hi_n++;
            }
        }
        my $hi_rms = $hi_n ? sqrt($hi_sum / $hi_n) : 0;
        my $snr = $hi_rms > 0 ? $p_h / $hi_rms : 0;
        push @details, {
            index     => $i + 1,
            name      => $gname,
            e0        => 0.0 + $d->bkg_e0,
            edge_step => 0.0 + $d->bkg_step,
            kmax      => 0.0 + $d->bkg_spl2,
            r_snr     => 0.0 + $snr,
            is_boxcar => ($gname =~ /boxcar/i) ? JSON::PP::true : JSON::PP::false,
        };
    }
    return { groups => \@names, group_details => \@details };
}

sub do_preprocess {
    my ($req) = @_;
    my $dcfg = $req->{data};
    my $data = _load_data_object($dcfg);

    if ($req->{save_prj}) {
        $data->write_athena($req->{save_prj});
    }

    my $out = {
        e0         => 0.0 + $data->bkg_e0,
        edge_step  => 0.0 + $data->bkg_step,
        rbkg       => 0.0 + $data->bkg_rbkg,
        kmax_data  => 0.0 + $data->bkg_spl2,
        kmin       => 0.0 + $data->fft_kmin,
        kmax       => 0.0 + $data->fft_kmax,
        k          => _to_num_array($data->get_array('k')),
        chi        => _to_num_array($data->get_array('chi')),
        kwin       => _to_num_array($data->get_array('kwin')),
        r          => _to_num_array($data->get_array('r')),
        chir_mag   => _to_num_array($data->get_array('chir_mag')),
        chir_re    => _to_num_array($data->get_array('chir_re')),
        chir_im    => _to_num_array($data->get_array('chir_im')),
        q          => _to_num_array($data->get_array('q')),
        chiq_re    => _to_num_array($data->get_array('chiq_re')),
    };

    if ($data->datatype ne 'chi') {
        $out->{energy} = _to_num_array($data->get_array('energy'));
        $out->{xmu}    = _to_num_array($data->get_array('xmu'));
        $out->{norm}   = _to_num_array($data->get_array('norm'));
        $out->{bkg}    = _to_num_array($data->get_array('bkg'));
        $out->{nder}   = _to_num_array($data->get_array('nder'));
    }

    return $out;
}

sub do_fit {
    my ($req) = @_;
    my $dcfg = $req->{data};
    my $data = _load_data_object($dcfg);

    # Display kweight for exported FT curves
    my $plot_kw = defined($req->{plot_kweight}) ? int($req->{plot_kweight}) : 2;
    $data->po->kweight($plot_kw);
    $data->_update('bft');

    # Save Athena .prj if requested
    if ($req->{save_prj}) {
        $data->write_athena($req->{save_prj});
    }

    # Build Demeter::Feff cache keyed by feff_inp path
    my %feff_cache;
    my @paths_objs;
    my @path_meta;

    for my $pcfg (@{$req->{paths}}) {
        my $feff_inp = $pcfg->{feff_inp} or die "Missing feff_inp for path";
        my $feff_dir = $pcfg->{feff_dir} or die "Missing feff_dir for path";
        if (!exists $feff_cache{$feff_inp}) {
            # Use a short ASCII temp directory for Demeter::Feff to avoid Fortran/IFEFFIT 128-char/Unicode path limits
            my $dws = tempdir('xas_feff_XXXXXX', TMPDIR => 1, CLEANUP => 1);
            $dws =~ s{\\}{/}g;
            my $staged_inp = "$dws/input_feff.inp";
            copy($feff_inp, $staged_inp) or die "Cannot copy $feff_inp to $staged_inp: $!";
            my $feff = Demeter::Feff->new(
                file      => $staged_inp,
                workspace => $dws,
                screen    => 0,
            );
            $feff->make_workspace($dws);
            $feff->potph;
            $feff->pathfinder;
            $feff_cache{$feff_inp} = $feff;
        }
        my $feff = $feff_cache{$feff_inp};
        my @sp_list = @{$feff->pathlist};
        my $sp;
        if (defined $pcfg->{target_reff}) {
            my $treff = 0.0 + $pcfg->{target_reff};
            my $tnleg = defined($pcfg->{target_nleg}) ? int($pcfg->{target_nleg}) : 2;
            my $tscat = $pcfg->{target_scatterer} || '';
            my $best_diff = 1e9;
            for my $cand (@sp_list) {
                next if int($cand->nleg) != $tnleg;
                if (length($tscat)) {
                    my $line = $cand->intrpline || '';
                    next unless $line =~ /\b\Q$tscat\E(?:\.\d+)?\b/;
                }
                my $diff = abs((0.0 + $cand->fuzzy) - $treff);
                if ($diff < $best_diff) {
                    $best_diff = $diff;
                    $sp = $cand;
                }
            }
        }
        if (!defined $sp) {
            my $idx0 = int($pcfg->{path_index} || 1) - 1;
            die "Path index " . ($idx0 + 1) . " out of range (only " . scalar(@sp_list) . " paths)"
                if $idx0 < 0 || $idx0 > $#sp_list;
            $sp = $sp_list[$idx0];
        }

        my $p_idx_num = int($pcfg->{path_index} || 1);
        my %pargs = (
            data   => $data,
            parent => $feff,
            sp     => $sp,
            name   => $pcfg->{label} || ("Path_" . $p_idx_num),
            s02    => $pcfg->{s02_expr},
            e0     => $pcfg->{e0_expr},
            delr   => $pcfg->{delr_expr},
            sigma2 => $pcfg->{sigma2_expr},
        );
        $pargs{n} = 0.0 + $pcfg->{n_override} if defined $pcfg->{n_override};
        $pargs{third} = $pcfg->{third_expr}   if defined $pcfg->{third_expr};

        my $path_obj = Demeter::Path->new(%pargs);
        push @paths_objs, $path_obj;
        push @path_meta, {
            label      => $pcfg->{label},
            reff       => 0.0 + $sp->fuzzy,
            orig_degen => 0.0 + $sp->n,
            nleg       => int($sp->nleg),
            intrpline  => $sp->intrpline,
        };
    }

    # Build GDS parameters
    my @gds_objs;
    for my $gcfg (@{$req->{gds}}) {
        push @gds_objs, Demeter::GDS->new(
            gds     => $gcfg->{gds},
            name    => $gcfg->{name},
            mathexp => "" . $gcfg->{mathexp},
        );
    }

    my $fit = Demeter::Fit->new(
        name  => $req->{fit_name} || 'xas_autofit',
        data  => [$data],
        paths => \@paths_objs,
        gds   => \@gds_objs,
    );

    $fit->fit;

    # Force FT evaluation of data, fit, and each path at the chosen plot k-weight
    $data->po->kweight($plot_kw);
    $data->fft;
    $data->bft;
    for my $po (@paths_objs) {
        $po->_update('all');
    }

    my $log_text = '';
    if ($req->{save_log}) {
        $fit->logfile($req->{save_log}, $req->{fit_name} || 'xas_autofit');
        if (open my $lfh, '<', $req->{save_log}) {
            local $/;
            $log_text = <$lfh>;
            close $lfh;
        }
    }

    my $fpj_saved = JSON::PP::false;
    if ($req->{save_fpj}) {
        $fit->serialize(file => $req->{save_fpj});
        $fpj_saved = (-e $req->{save_fpj}) ? JSON::PP::true : JSON::PP::false;
    }

    # Collect fitted GDS values and uncertainties
    my @gds_results;
    for my $g (@gds_objs) {
        push @gds_results, {
            name    => $g->name,
            gds     => $g->gds,
            mathexp => $g->mathexp,
            bestfit => defined($g->bestfit) ? (0.0 + $g->bestfit) : undef,
            error   => defined($g->error)   ? (0.0 + $g->error)   : 0.0,
        };
    }

    # Collect evaluated path parameters and individual path curves
    my @path_results;
    for my $i (0 .. $#paths_objs) {
        my $po = $paths_objs[$i];
        my $pm = $path_meta[$i];
        my $reff = $pm->{reff};
        my $delr_val = defined($po->delr_value) ? (0.0 + $po->delr_value) : 0.0;
        push @path_results, {
            label        => $pm->{label},
            reff         => $reff,
            r_fit        => $reff + $delr_val,
            orig_degen   => $pm->{orig_degen},
            n_used       => 0.0 + $po->n,
            nleg         => $pm->{nleg},
            s02_value    => defined($po->s02_value)    ? (0.0 + $po->s02_value)    : 0.0,
            s02_stderr   => defined($po->s02_stderr)   ? (0.0 + $po->s02_stderr)   : 0.0,
            e0_value     => defined($po->e0_value)     ? (0.0 + $po->e0_value)     : 0.0,
            e0_stderr    => defined($po->e0_stderr)    ? (0.0 + $po->e0_stderr)    : 0.0,
            delr_value   => $delr_val,
            delr_stderr  => defined($po->delr_stderr)  ? (0.0 + $po->delr_stderr)  : 0.0,
            sigma2_value => defined($po->sigma2_value) ? (0.0 + $po->sigma2_value) : 0.0,
            sigma2_stderr=> defined($po->sigma2_stderr)? (0.0 + $po->sigma2_stderr): 0.0,
            k            => _to_num_array($po->get_array('k')),
            chi          => _to_num_array($po->get_array('chi')),
            r            => _to_num_array($po->get_array('r')),
            chir_mag     => _to_num_array($po->get_array('chir_mag')),
            chir_re      => _to_num_array($po->get_array('chir_re')),
            chir_im      => _to_num_array($po->get_array('chir_im')),
        };
    }

    # Parse correlations from fit log if available
    my %correlations;
    if ($log_text) {
        while ($log_text =~ /Correlations between variables:\s*(.*?)(?:\n\n|\Z)/sg) {
            my $block = $1;
            for my $line (split /\n/, $block) {
                if ($line =~ /^\s*(\w+)\s*&\s*(\w+)\s*-->\s*([+-]?[0-9.]+)/) {
                    $correlations{"$1 & $2"} = 0.0 + $3;
                }
            }
        }
    }

    my $curves = {
        plot_kweight => $plot_kw,
        k            => _to_num_array($data->get_array('k')),
        chi_data     => _to_num_array($data->get_array('chi')),
        chi_fit      => _to_num_array($data->get_array('chi', 'fit')),
        kwin         => _to_num_array($data->get_array('kwin')),
        r            => _to_num_array($data->get_array('r')),
        chir_mag_data=> _to_num_array($data->get_array('chir_mag')),
        chir_mag_fit => _to_num_array($data->get_array('chir_mag', 'fit')),
        chir_re_data => _to_num_array($data->get_array('chir_re')),
        chir_re_fit  => _to_num_array($data->get_array('chir_re', 'fit')),
        chir_im_data => _to_num_array($data->get_array('chir_im')),
        chir_im_fit  => _to_num_array($data->get_array('chir_im', 'fit')),
        rwin         => _to_num_array($data->get_array('rwin')),
        q            => _to_num_array($data->get_array('q')),
        chiq_re_data => _to_num_array($data->get_array('chiq_re')),
        chiq_re_fit  => _to_num_array($data->get_array('chiq_re', 'fit')),
    };
    if ($data->datatype ne 'chi') {
        $curves->{energy} = _to_num_array($data->get_array('energy'));
        $curves->{xmu}    = _to_num_array($data->get_array('xmu'));
        $curves->{norm}   = _to_num_array($data->get_array('norm'));
        $curves->{bkg}    = _to_num_array($data->get_array('bkg'));
        $curves->{nder}   = _to_num_array($data->get_array('nder'));
    }

    return {
        statistics => {
            r_factor           => 0.0 + $fit->r_factor,
            chi_square         => 0.0 + $fit->chi_square,
            reduced_chi_square => 0.0 + $fit->chi_reduced,
            n_idp              => 0.0 + $fit->n_idp,
            n_varys            => int($fit->n_varys),
            happiness          => defined($fit->happiness) ? (0.0 + $fit->happiness) : undef,
            e0_data            => 0.0 + $data->bkg_e0,
            edge_step          => 0.0 + $data->bkg_step,
            kmin               => 0.0 + $data->fft_kmin,
            kmax               => 0.0 + $data->fft_kmax,
            rmin               => 0.0 + $data->bft_rmin,
            rmax               => 0.0 + $data->bft_rmax,
        },
        gds          => \@gds_results,
        paths        => \@path_results,
        correlations => \%correlations,
        curves       => $curves,
        log_text     => $log_text,
        fpj_saved    => $fpj_saved,
    };
}
