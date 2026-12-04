#include <stdio.h>
#include "void_library.h"
#include <omp.h>
#include <math.h>


// Determine the volume overlap fraction between two spheres
// Rv - Radius of previously detected void, Rc - Radius of void candidate, d2 - Squared distance between void and candidate centres.
float calc_void_overlap(float Rv, float Rc, float d2)
{
  float a, b, c, d;

  // no overlap if voids are not touching
  if (d2 >= ((Rv + Rc)*(Rv + Rc)))  return 0.;
  
  d = sqrt(d2);

  // expression from: https://mathworld.wolfram.com/Sphere-SphereIntersection.html
  a = (Rv + Rc - d) * (Rv + Rc - d);
  b = (d*d + 2*d*Rc - 3*Rc*Rc + 2*d*Rv + 6*Rc*Rv - 3*Rv*Rv);
  c = 1 / (16 * d * Rc*Rc*Rc);

  return a * b * c;
}


// This routine computes the distance between a cell and voids already identified
// if that distance is smaller than the sum of their radii then the cell can not
// host a void as it will overlap with the other void
int num_voids_around1_wrap(float void_overlap, long total_voids_found, int xdim, int ydim, int zdim,
		      	   int i, int j, int k, float *void_radius, int *void_pos, float R_grid, int threads)
{
  float tot_overlap = 0.f;

  #pragma omp parallel for num_threads(threads)
  for (long l = 0; l < total_voids_found; l++)
    {
      float current_overlap;
      #pragma omp atomic read
      current_overlap = tot_overlap;
      if (current_overlap > void_overlap) continue;

      int dx = i - void_pos[3*l+0];
      int dy = j - void_pos[3*l+1];
      int dz = k - void_pos[3*l+2];
      if (dx > xdim/2) dx -= xdim;
      if (dx < -xdim/2) dx += xdim;
      if (dy > ydim/2) dy -= ydim;
      if (dy < -ydim/2) dy += ydim;
      if (dz > zdim/2) dz -= zdim;
      if (dz < -zdim/2) dz += zdim;

      int dist2 = dx*dx + dy*dy + dz*dz;
      float radius_sum = void_radius[l] + R_grid;
      if (dist2 < radius_sum*radius_sum)
        {
          float overlap_frac = calc_void_overlap(void_radius[l], R_grid, dist2);
          #pragma omp atomic update
          tot_overlap += overlap_frac;
        }
    }

  return tot_overlap > void_overlap;
}


int num_voids_around1(float void_overlap, long total_voids_found, int xdim, int ydim, int zdim,
		      int i, int j, int k, float *void_radius, int *void_pos, float R_grid, int threads)
{
  float tot_overlap = 0.f;

  #pragma omp parallel for num_threads(threads)
  for (long l = 0; l < total_voids_found; l++)
    {
      float current_overlap;
      #pragma omp atomic read
      current_overlap = tot_overlap;
      if (current_overlap > void_overlap) continue;

      int dx = i - void_pos[3*l+0];
      int dy = j - void_pos[3*l+1];
      int dz = k - void_pos[3*l+2];

      int dist2 = dx*dx + dy*dy + dz*dz;
      float radius_sum = void_radius[l] + R_grid;
      if (dist2 < radius_sum*radius_sum)
        {
          float overlap_frac = calc_void_overlap(void_radius[l], R_grid, dist2);
          #pragma omp atomic update
          tot_overlap += overlap_frac;
        }
    }

  return tot_overlap > void_overlap;
}


int num_voids_around2_wrap(float void_overlap, long *in_void, float R_grid2, float cell_frac,
                           int Ncells, int xdim, int ydim, int zdim, int yzdim, int i, int j, int k)
{
  float tot_overlap = 0.f;
  for (int l = -Ncells; l <= Ncells; l++)
    {
      int i1 = i+l;
      if (i1 >= xdim) i1 -= xdim;
      if (i1 < 0) i1 += xdim;
      for (int m = -Ncells; m <= Ncells; m++)
        {
          int j1 = j+m;
          if (j1 >= ydim) j1 -= ydim;
          if (j1 < 0) j1 += ydim;
          for (int n = -Ncells; n <= Ncells; n++)
            {
              int k1 = k+n;
              if (k1 >= zdim) k1 -= zdim;
              if (k1 < 0) k1 += zdim;
              long num = (long)yzdim*i1 + (long)zdim*j1 + k1;
              if (in_void[num] <= 0) continue;
              float dist2 = l*l + m*m + n*n;
              if (dist2 <= R_grid2)
                {
                  tot_overlap += cell_frac;
                  if (tot_overlap > void_overlap) return 1;
                }
            }
        }
    }
  return tot_overlap > void_overlap;
}


int num_voids_around2(float void_overlap, long *in_void, float R_grid2, float cell_frac,
                      int Ncells, int xdim, int ydim, int zdim, int yzdim, int i, int j, int k)
{
  float tot_overlap = 0.f;
  for (int l = -Ncells; l <= Ncells; l++)
    {
      int i1 = i+l;
      for (int m = -Ncells; m <= Ncells; m++)
        {
          int j1 = j+m;
          for (int n = -Ncells; n <= Ncells; n++)
            {
              int k1 = k+n;
              long num = (long)yzdim*i1 + (long)zdim*j1 + k1;
              if (in_void[num] <= 0) continue;
              float dist2 = l*l + m*m + n*n;
              if (dist2 <= R_grid2)
                {
                  tot_overlap += cell_frac;
                  if (tot_overlap > void_overlap) return 1;
                }
            }
        }
    }
  return tot_overlap > void_overlap;
}


// This routine marks surrounding cells belonging to void with a void ID and accounts for void merging.
// Returns the void ID.
int mark_void_region_wrap(float void_merge, long *in_void, long total_voids_found, float R_grid2, float cell_frac,                                 
                          int Ncells, int xdim, int ydim, int zdim, int yzdim, int i, int j, int k)
{
  int l, m, n, i1, j1, k1;
  long number, void_id=0;
  float dist2, merge_frac=0;

  for (l=-Ncells; l<=Ncells; l++)
    {
      //i1 = (i+l+dims)%dims;
      i1 = i+l;
      if (i1>=xdim) i1 = i1-xdim;
      if (i1<0)     i1 = i1+xdim;
		      
      for (m=-Ncells; m<=Ncells; m++)
	{
	  //j1 = (j+m+dims)%dims;
	  j1 = j+m;
	  if (j1>=ydim) j1 = j1-ydim;
	  if (j1<0)     j1 = j1+ydim;

	  for (n=-Ncells; n<=Ncells; n++)
	    {
	      //k1 = (k+n+dims)%dims;
	      k1 = k+n;
	      if (k1>=zdim) k1 = k1-zdim;
	      if (k1<0)     k1 = k1+zdim;

	      dist2 = l*l + m*m + n*n;
	      if (dist2<=R_grid2)
		{
		  number = yzdim*i1 + zdim*j1 + k1;
		  //determine overlap fraction
		  if (in_void[number] > 0 && void_merge != 0)
		    {
		      merge_frac += cell_frac;
	              void_id = in_void[number];
		    }
		  else if (in_void[number] == 0)
		    {
		      in_void[number] += total_voids_found;
		    }
		  //merge voids if overlap detected
		  if (merge_frac > 1 - void_merge)
		    {
	              goto merge_void;
		    }
		}
	    }
	}
    } 
  return total_voids_found;

  merge_void:
    for (l=-Ncells; l<=Ncells; l++)
      {
        //i1 = (i+l+dims)%dims;
        i1 = i+l;
        if (i1>=xdim) i1 = i1-xdim;
        if (i1<0)     i1 = i1+xdim;
          	      
        for (m=-Ncells; m<=Ncells; m++)
          {
            //j1 = (j+m+dims)%dims;
            j1 = j+m;
            if (j1>=ydim) j1 = j1-ydim;
            if (j1<0)     j1 = j1+ydim;

            for (n=-Ncells; n<=Ncells; n++)
              {
                //k1 = (k+n+dims)%dims;
                k1 = k+n;
                if (k1>=zdim) k1 = k1-zdim;
                if (k1<0)     k1 = k1+zdim;

                dist2 = l*l + m*m + n*n;
                if (dist2<=R_grid2)
          	{
          	  number = yzdim*i1 + zdim*j1 + k1;
          	  in_void[number] = void_id;
          	}
              }
          }
      } 
    return void_id;
}


// This routine marks surrounding cells belonging to void with a void ID and accounts for void merging.
// Returns the void ID.
int mark_void_region(float void_merge, long *in_void, long total_voids_found, float R_grid2, float cell_frac,                                 
                     int Ncells, int xdim, int ydim, int zdim, int yzdim, int i, int j, int k)
{
  int l, m, n, i1, j1, k1;
  long number, void_id=0;
  float dist2, merge_frac=0;

  for (l=-Ncells; l<=Ncells; l++)
    {
      i1 = i+l;
      for (m=-Ncells; m<=Ncells; m++)
	{
	  j1 = j+m;
	  for (n=-Ncells; n<=Ncells; n++)
	    {
	      k1 = k+n;
	      dist2 = l*l + m*m + n*n;
	      if (dist2<=R_grid2)
		{
		  number = yzdim*i1 + zdim*j1 + k1;
		  //determine overlap fraction
		  if (in_void[number] > 0 && void_merge != 0)
		    {
		      merge_frac += cell_frac;
	              void_id = in_void[number];
		    }
		  else if (in_void[number] == 0)
		    {
		      in_void[number] += total_voids_found;
		    }
		  //merge voids if overlap detected
		  if (merge_frac > 1 - void_merge)
		    {
	              goto merge_void;
		    }
		}
	    }
	}
    } 
  return total_voids_found;

  merge_void:
    for (l=-Ncells; l<=Ncells; l++)
      {
        i1 = i+l;
        for (m=-Ncells; m<=Ncells; m++)
          {
            j1 = j+m;
            for (n=-Ncells; n<=Ncells; n++)
              {
                k1 = k+n;
                dist2 = l*l + m*m + n*n;
                if (dist2<=R_grid2)
          	{
          	  number = yzdim*i1 + zdim*j1 + k1;
          	  in_void[number] = void_id;
          	}
              }
          }
      } 
    return void_id;
}
