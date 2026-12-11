from django import forms


class OrderForm(forms.Form):
    purchase_date = forms.DateField(input_formats=["%Y-%m-%d"])
    promised_delivery_date = forms.DateField(input_formats=["%Y-%m-%d"])
    item_count = forms.IntegerField(min_value=1, max_value=2_147_483_647)
    items_total_brl = forms.DecimalField(max_digits=12, decimal_places=2, min_value=0)
    freight_total_brl = forms.DecimalField(max_digits=12, decimal_places=2, min_value=0)

    def clean(self):
        cleaned = super().clean()
        purchase = cleaned.get("purchase_date")
        promised = cleaned.get("promised_delivery_date")
        if purchase and promised and promised < purchase:
            self.add_error("promised_delivery_date", "Promised delivery cannot precede purchase.")
        return cleaned
