variable "project_id" {
  type        = string
  description = "The Google Cloud Project ID where the GKE cluster will be created."
  default     = "gcp-ml-platform-project"
}

variable "region" {
  type        = string
  description = "The GCP region to deploy infrastructure in."
  default     = "us-central1"
}

variable "cluster_name" {
  type        = string
  description = "The name of the Google Kubernetes Engine (GKE) cluster."
  default     = "ml-platform-cluster"
}

variable "node_type" {
  type        = string
  description = "The virtual machine machine-type for GKE nodes."
  default     = "e2-medium"
}

variable "node_count" {
  type        = number
  description = "The starting number of nodes in the GKE cluster node pool."
  default     = 2
}
